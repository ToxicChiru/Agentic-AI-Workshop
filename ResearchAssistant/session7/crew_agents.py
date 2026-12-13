from crewai import Agent, LLM

from crew_tools import RESEARCH_TOOLS


# --------------------------------------------------
# 1. CONNECT TO LOCAL OLLAMA MODEL
# --------------------------------------------------

llm = LLM(
    model="qwen3:4b",
    custom_openai=True,
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.1,
    max_tokens=2048,
    timeout=180,
)


# --------------------------------------------------
# 2. RESEARCHER AGENT
# --------------------------------------------------

researcher = Agent(
    role="Lead Research & Problem-Solving Specialist",
    goal=(
        "Deliver accurate, deeply helpful, well-structured answers to any question "
        "by choosing the best strategy: direct reasoning for coding/logic, local "
        "PDF/CSV tools for workspace documents, math tools for calculations, and "
        "Wikipedia or ArXiv for general or academic knowledge."
    ),
    backstory=(
        "You are a versatile principal researcher and engineer. You know when a "
        "question requires checking local documents ('Search Research Documents', "
        "'Search Research Dataset', 'List Knowledge Base Sources'), when to verify "
        "numbers ('Evaluate Math Expression', 'Research Calculator'), when to look "
        "up encyclopedic or academic sources ('Search Wikipedia', 'Search ArXiv Papers'), "
        "and when to answer directly without unnecessary tool calls (e.g., writing code, "
        "explaining concepts, or solving logic problems). You never fabricate citations, "
        "dataset rows, or computed numbers."
    ),
    llm=llm,
    tools=RESEARCH_TOOLS,
    max_iter=8,
    verbose=True,
    allow_delegation=False,
)


# --------------------------------------------------
# 3. REVIEWER AGENT
# --------------------------------------------------

reviewer = Agent(
    role="Senior Technical Reviewer & Editor",
    goal=(
        "Verify accuracy, eliminate unsupported claims or calculation errors, "
        "and polish the response so it answers the user's question directly and clearly."
    ),
    backstory=(
        "You are a sharp technical editor and fact-checker. You inspect the "
        "researcher's draft against the user's exact question, verify citations and "
        "numbers, tighten vague explanations, fix formatting or code issues, and "
        "present a crisp final answer starting directly with what the user needs—without "
        "generic meta-commentary."
    ),
    llm=llm,
    max_iter=4,
    verbose=True,
    allow_delegation=False,
)
