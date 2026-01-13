import asyncio
import os
import google.generativeai as genai
from typing import List, Any, Dict
from dotenv import load_dotenv

# Modern implementation using google-generativeai and Gemini models

class Agent:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    async def run(self, input_data: Any) -> Any:
        raise NotImplementedError

class LlmAgent(Agent):
    def __init__(self, name: str, model_name: str, instruction: str, description: str, tools: List = None, output_key: str = None):
        super().__init__(name, description)
        self.model_name = model_name
        self.instruction = instruction
        self.tools = tools or []
        self.output_key = output_key
        # Initialize the model
        self.model = genai.GenerativeModel(model_name)

    async def run(self, input_data: str) -> Dict[str, Any]:
        print(f"[{self.name}] Starting task...")
        # Construct the prompt
        prompt = f"{self.instruction}\n\nInput: {input_data}"
        
        max_retries = 3
        base_delay = 20 # Increased base delay
        
        for attempt in range(max_retries):
            try:
                # Use the async method provided by the modern SDK
                response = await self.model.generate_content_async(prompt)
                result = response.text
                break # Success
            except Exception as e:
                if "429" in str(e) or "Resource has been exhausted" in str(e):
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        print(f"[{self.name}] Rate limit hit. Retrying in {delay}s...")
                        await asyncio.sleep(delay)
                    else:
                        print(f"[{self.name}] Error: Rate limit exceeded after retries.")
                        result = "Error: Rate limit exceeded."
                else:
                    print(f"[{self.name}] Error: {e}")
                    result = f"Error generating response: {e}"
                    break

        print(f"[{self.name}] Finished.")
        
        if self.output_key:
            return {self.output_key: result}
        return {"output": result}

class ParallelAgent(Agent):
    def __init__(self, name: str, sub_agents: List[Agent], description: str):
        super().__init__(name, description)
        self.sub_agents = sub_agents

    async def run(self, input_data: str) -> Dict[str, Any]:
        print(f"[{self.name}] Starting parallel execution of {len(self.sub_agents)} agents...")
        
        # Stagger execution to avoid burst rate limits
        tasks = []
        for i, agent in enumerate(self.sub_agents):
            if i > 0:
                await asyncio.sleep(5) # 5 second stagger
            tasks.append(agent.run(input_data))
            
        results = await asyncio.gather(*tasks)
        
        # Merge dictionaries
        merged_result = {}
        for res in results:
            if isinstance(res, dict):
                merged_result.update(res)
        
        print(f"[{self.name}] All sub-agents finished. Results keys: {list(merged_result.keys())}")
        return merged_result

class SequentialAgent(Agent):
    def __init__(self, name: str, sub_agents: List[Agent], description: str):
        super().__init__(name, description)
        self.sub_agents = sub_agents

    async def run(self, input_data: str) -> Dict[str, Any]:
        print(f"[{self.name}] Starting sequential pipeline...")
        current_data = input_data
        context = {}
        
        for agent in self.sub_agents:
            print(f"[{self.name}] Running sub-agent: {agent.name}")
            if isinstance(agent, ParallelAgent):
                # Parallel agent takes the original input
                result = await agent.run(current_data)
                context.update(result)
            elif isinstance(agent, LlmAgent) and agent.name == "MergerAgent":
                # Merger agent takes the context formatted into the prompt
                # We need to format the instruction with the context
                try:
                    formatted_instruction = agent.instruction.format(**context)
                except KeyError as e:
                    print(f"[{self.name}] Warning: Missing key for merger: {e}")
                    print(f"[{self.name}] Current context keys: {list(context.keys())}")
                    formatted_instruction = agent.instruction # Fallback
                    
                # Create a temporary agent with formatted instruction
                temp_agent = LlmAgent(
                    name=agent.name,
                    model_name=agent.model_name,
                    instruction=formatted_instruction,
                    description=agent.description,
                    output_key=agent.output_key
                )
                result = await temp_agent.run("Generate the report based on the instructions.")
                context.update(result)
            else:
                # Generic sequential step
                result = await agent.run(current_data)
                if isinstance(result, dict):
                    context.update(result)
                else:
                    current_data = result 
            
            print(f"[{self.name}] Context updated. Keys: {list(context.keys())}")
        
        print(f"[{self.name}] Pipeline finished.")
        return context

# --- Main Application ---

# Using a modern Gemini model
GEMINI_MODEL = "gemini-flash-latest" 

async def main():
    # Load environment variables
    load_dotenv()
    
    # Check API Key
    if "GOOGLE_API_KEY" not in os.environ:
        print("WARNING: GOOGLE_API_KEY not found in environment. API calls will fail.")
        return
    else:
        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        print("Available models:")
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    print(f" - {m.name}")
        except Exception as e:
            print(f"Error listing models: {e}")
    
    # --- 1. Define Researcher Sub-Agents ---
    
    # Agent 1: Technical Researcher
    technical_researcher = LlmAgent(
        name="TechnicalResearcher",
        model_name=GEMINI_MODEL,
        instruction="""You are an expert Technical Researcher. 
        Your goal is to research the technical aspects, underlying principles, and scientific details of the given topic.
        Summarize your findings in a detailed technical overview (2-3 paragraphs).
        Output *only* the summary.
        """,
        description="Researches technical and scientific aspects.",
        output_key="technical_result"
    )

    # Agent 2: Business & Stock Market Researcher
    business_researcher = LlmAgent(
        name="BusinessResearcher",
        model_name=GEMINI_MODEL,
        instruction="""You are an expert Business and Stock Market Analyst.
        Your goal is to research the market size, key companies, stock market trends, and economic impact related to the given topic.
        Summarize your findings in a business report (2-3 paragraphs).
        Output *only* the summary.
        """,
        description="Researches business and market aspects.",
        output_key="business_result"
    )

    # Agent 3: General News & Public Impact Researcher
    news_researcher = LlmAgent(
        name="NewsResearcher",
        model_name=GEMINI_MODEL,
        instruction="""You are a General News Reporter and Sociologist.
        Your goal is to research the latest news, public opinion, societal impact, and ethical considerations of the given topic.
        Summarize your findings in a news and impact overview (2-3 paragraphs).
        Output *only* the summary.
        """,
        description="Researches general news and public impact.",
        output_key="news_result"
    )

    # --- 2. Create the ParallelAgent ---
    parallel_research_agent = ParallelAgent(
        name="ParallelResearchGroup",
        sub_agents=[technical_researcher, business_researcher, news_researcher],
        description="Runs technical, business, and news research in parallel."
    )

    # --- 3. Define the Merger Agent ---
    merger_agent = LlmAgent(
        name="MergerAgent",
        model_name=GEMINI_MODEL,
        instruction="""You are a Chief Editor and Research Synthesizer.
        Your task is to combine the research findings from different experts into a comprehensive final report.
        
        **Input Summaries:**
        * **Technical Details:** {technical_result}
        * **Business & Market:** {business_result}
        * **News & Public Impact:** {news_result}
        
        **Output Format:**
        # Comprehensive Research Report
        
        ## Technical Deep Dive
        [Synthesize the technical findings here]
        
        ## Business & Market Analysis
        [Synthesize the business and stock market findings here]
        
        ## News & Societal Impact
        [Synthesize the news and public impact findings here]
        
        ## Executive Summary & Conclusion
        [Provide a final conclusion merging all perspectives]
        
        Ensure the report is cohesive, well-formatted in Markdown, and strictly based on the provided inputs.
        """,
        description="Merges research results into a final report.",
        output_key="final_report"
    )

    # --- 4. Create the SequentialAgent ---
    pipeline = SequentialAgent(
        name="ResearchPipeline",
        sub_agents=[parallel_research_agent, merger_agent],
        description="Executes parallel research followed by synthesis."
    )

    # --- 5. Run the Pipeline ---
    print("\n--- AI Parallel Research Agent System (Modern Gemini API) ---")
    
    import sys
    topic = "quantum computer"
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
        
    print(f"\nStarting research on: {topic}...\n")
    
    try:
        result = await pipeline.run(topic)
        
        print("\n\n" + "="*50)
        print("FINAL RESEARCH REPORT")
        print("="*50 + "\n")
        print(result.get("final_report", "No report generated."))
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    asyncio.run(main())
