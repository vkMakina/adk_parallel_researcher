from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = "gemini-2.5-flash"

# --- 1. Define Researcher Sub-Agents ---
    
# Agent 1: Technical Researcher
technical_researcher = LlmAgent(
    name="TechnicalResearcher",
    model=GEMINI_MODEL,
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
    model=GEMINI_MODEL,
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
    model=GEMINI_MODEL,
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
    model=GEMINI_MODEL,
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
agent = SequentialAgent(
    name="ResearchPipeline",
    sub_agents=[parallel_research_agent, merger_agent],
    description="Executes parallel research followed by synthesis."
)

root_agent = agent
