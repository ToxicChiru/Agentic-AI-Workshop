import json
from typing import Literal

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver

from tools import (
    calculator as run_calculator,
    retrieve_information as run_retrieve_information,
    search_dataset as run_search_dataset,
)


@tool("calculator")
def calculator_tool(
    operation: Literal["sum", "average", "maximum", "minimum"],
    numbers: list[float],
) -> str:
    """Calculate the sum, average, maximum, or minimum of numbers."""
    return str(run_calculator(operation, numbers))


@tool("search_dataset")
def search_dataset_tool(query: str) -> str:
    """Search the local research dataset for matching records."""
    result = run_search_dataset(query)
    if isinstance(result, list):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


@tool("retrieve_information")
def retrieve_information_tool(topic: str) -> str:
    """Retrieve a research dataset record by its topic."""
    result = run_retrieve_information(topic)
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


agent = create_agent(
    model=ChatOllama(model="qwen3:4b", temperature=0),
    tools=[calculator_tool, search_dataset_tool, retrieve_information_tool],
    system_prompt=(
        "You are a research assistant. Use the available tools for calculations "
        "and questions about the local research dataset. Base dataset answers "
        "only on tool results; do not invent records."
    ),
    checkpointer=MemorySaver(),
)
