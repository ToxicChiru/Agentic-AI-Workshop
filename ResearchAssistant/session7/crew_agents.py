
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
    temperature=0
)


# --------------------------------------------------
# 2. RESEARCHER AGENT
# --------------------------------------------------

researcher = Agent(
    role="Researcher",
    goal=(
        "Investigate the given research topic and prepare "
        "a clear, informative and technically accurate answer."
    ),
    backstory=(
        "You are an experienced research assistant with "
        "knowledge across science, engineering and technology. "
        "You explain concepts systematically and identify "
        "important technical details."
    ),
    llm=llm,
    tools=RESEARCH_TOOLS,
    verbose=True,
    allow_delegation=False
)


# --------------------------------------------------
# 3. REVIEWER AGENT
# --------------------------------------------------

reviewer = Agent(
    role="Research Reviewer",
    goal=(
        "Evaluate the researcher's answer for accuracy, "
        "clarity, relevance and completeness."
    ),
    backstory=(
        "You are a critical academic reviewer. You examine "
        "research responses carefully, identify unsupported "
        "claims and recommend improvements."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)
