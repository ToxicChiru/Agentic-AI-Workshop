
import csv
from pathlib import Path

from crewai.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

CSV_PATH = BASE_DIR / "data" / "research_data.csv"

VECTOR_DB_PATH = BASE_DIR / "vector_db"
SESSION6_VECTOR_DB_PATH = BASE_DIR.parent / "session6" / "vector_db"


# --------------------------------------------------
# 1. PDF DOCUMENT SEARCH TOOL
# --------------------------------------------------

@tool("Search Research Documents")
def search_research_documents(query: str) -> str:
    """Search uploaded research PDFs using semantic similarity.
    Returns relevant passages with source filenames and page numbers."""

    try:
        embeddings = OllamaEmbeddings(
            model="nomic-embed-text"
        )

        db_path = VECTOR_DB_PATH
        vector_store = Chroma(
            collection_name="research_documents",
            embedding_function=embeddings,
            persist_directory=str(db_path)
        )

        if (
            vector_store._collection.count() == 0
            and SESSION6_VECTOR_DB_PATH.exists()
        ):
            vector_store = Chroma(
                collection_name="research_documents",
                embedding_function=embeddings,
                persist_directory=str(SESSION6_VECTOR_DB_PATH)
            )

        results = vector_store.similarity_search(
            query,
            k=4
        )

        if not results:
            return "No relevant document passages found."

        output = []

        for index, result in enumerate(results, start=1):

            source = result.metadata.get("source", "Unknown")
            page = result.metadata.get("page", "Unknown")

            output.append(
                f"\nResult {index}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content:\n{result.page_content}\n"
            )

        return "\n".join(output)

    except Exception as e:
        return f"Document search error: {str(e)}"


# --------------------------------------------------
# 2. CSV DATASET SEARCH TOOL
# --------------------------------------------------

@tool("Search Research Dataset")
def search_dataset(query: str) -> str:
    """Search the local research CSV dataset using a keyword."""

    try:
        results = []

        with open(CSV_PATH, "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                searchable_text = " ".join(
                    row.values()
                ).lower()

                if query.lower() in searchable_text:
                    results.append(str(row))

        if results:
            return "\n".join(results)

        return "No matching dataset records found."

    except Exception as e:
        return f"Dataset search error: {str(e)}"


# --------------------------------------------------
# 3. CSV TOPIC RETRIEVAL TOOL
# --------------------------------------------------

@tool("Retrieve Dataset Topic")
def retrieve_information(topic: str) -> str:
    """Retrieve the complete CSV record for a specific research topic."""

    try:
        with open(CSV_PATH, "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["topic"].lower() == topic.lower():
                    return str(row)

        return f"No information available for {topic}."

    except Exception as e:
        return f"Dataset retrieval error: {str(e)}"


# --------------------------------------------------
# 4. CALCULATOR TOOL
# --------------------------------------------------

@tool("Research Calculator")
def calculator(operation: str, numbers: list[float]) -> str:
    """Perform numerical calculations: sum, average, maximum or minimum."""

    try:
        if not numbers:
            return "Please provide at least one number."

        if operation == "sum":
            result = sum(numbers)

        elif operation == "average":
            result = sum(numbers) / len(numbers)

        elif operation == "maximum":
            result = max(numbers)

        elif operation == "minimum":
            result = min(numbers)

        else:
            return "Unsupported operation."

        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


# --------------------------------------------------
# REGISTER ALL CREWAI TOOLS
# --------------------------------------------------

RESEARCH_TOOLS = [
    search_research_documents,
    search_dataset,
    retrieve_information,
    calculator
]
