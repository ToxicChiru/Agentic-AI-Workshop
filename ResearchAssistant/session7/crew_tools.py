import ast
import csv
import hashlib
import json
import math
import operator
import sqlite3
import statistics
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from crewai.tools import tool
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "data" / "research_data.csv"
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_PATH = BASE_DIR / "vector_db"
SESSION6_VECTOR_DB_PATH = BASE_DIR.parent / "session6" / "vector_db"

_HTTP_HEADERS = {"User-Agent": "AgenticResearchAssistant/1.0"}


def _get_active_vector_dbs() -> list[Path]:
    """Return existing vector DB directories that contain at least one chunk."""
    dbs = []
    for db_dir in (VECTOR_DB_PATH, SESSION6_VECTOR_DB_PATH):
        sqlite_file = db_dir / "chroma.sqlite3"
        if not sqlite_file.exists():
            continue
        try:
            conn = sqlite3.connect(str(sqlite_file))
            count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            conn.close()
            if count > 0:
                dbs.append(db_dir)
        except sqlite3.Error:
            continue
    return dbs


def index_uploaded_pdfs(pdf_paths: list[Path]) -> tuple[int, int, int]:
    """Extract, chunk, and index PDF files into session7/vector_db."""
    documents: list[Document] = []
    processed_files = 0

    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        file_had_text = False
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                file_had_text = True
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_number,
                        },
                    )
                )
        if file_had_text:
            processed_files += 1

    if not documents:
        return processed_files, 0, 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = Chroma(
        collection_name="research_documents",
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH),
    )

    ids = [
        hashlib.sha256((str(c.metadata) + c.page_content).encode("utf-8")).hexdigest()
        for c in chunks
    ]

    batch_size = 10
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        vector_store.add_documents(documents=chunks[start:end], ids=ids[start:end])

    return processed_files, len(documents), len(chunks)


# --------------------------------------------------
# 1. PDF DOCUMENT SEARCH TOOL
# --------------------------------------------------

@tool("Search Research Documents")
def search_research_documents(query: str) -> str:
    """Search uploaded and course research PDFs using semantic similarity.
    Returns the most relevant passages with source filenames and page numbers."""

    try:
        active_dbs = _get_active_vector_dbs()
        if not active_dbs:
            return "No indexed PDF documents are currently available."

        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        scored_hits: list[tuple[float, Document]] = []

        for db_dir in active_dbs:
            vector_store = Chroma(
                collection_name="research_documents",
                embedding_function=embeddings,
                persist_directory=str(db_dir),
            )
            scored_hits.extend(vector_store.similarity_search_with_score(query, k=4))

        if not scored_hits:
            return "No relevant document passages found."

        scored_hits.sort(key=lambda pair: pair[1])
        seen = set()
        output = []
        rank = 1

        for doc, _score in scored_hits:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")
            dedup_key = (source, page, doc.page_content[:80])
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            output.append(
                f"\nResult {rank}\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content:\n{doc.page_content}\n"
            )
            rank += 1
            if rank > 4:
                break

        return "\n".join(output) if output else "No relevant document passages found."

    except Exception as e:
        return f"Document search error: {str(e)}"


# --------------------------------------------------
# 2. CSV DATASET SEARCH TOOL
# --------------------------------------------------

@tool("Search Research Dataset")
def search_dataset(query: str) -> str:
    """Search all columns of the local research CSV dataset using a keyword."""

    try:
        results = []
        with open(CSV_PATH, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                searchable_text = " ".join(
                    v for v in row.values() if v is not None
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
# 4. KNOWLEDGE BASE INVENTORY TOOL
# --------------------------------------------------

@tool("List Knowledge Base Sources")
def list_knowledge_sources() -> str:
    """List what PDF files and CSV dataset topics are stored locally."""

    summary = []
    if CSV_PATH.exists():
        try:
            with open(CSV_PATH, "r", encoding="utf-8") as f:
                topics = [row.get("topic", "") for row in csv.DictReader(f) if row.get("topic")]
            summary.append(f"CSV Dataset ({len(topics)} topics): {', '.join(topics)}")
        except Exception as e:
            summary.append(f"CSV Dataset error: {e}")

    pdf_sources: set[str] = set()
    total_chunks = 0
    for db_dir in _get_active_vector_dbs():
        sqlite_file = db_dir / "chroma.sqlite3"
        try:
            conn = sqlite3.connect(str(sqlite_file))
            total_chunks += conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            rows = conn.execute(
                "SELECT DISTINCT string_value FROM embedding_metadata WHERE key = 'source'"
            ).fetchall()
            conn.close()
            for (src,) in rows:
                if src:
                    pdf_sources.add(src)
        except sqlite3.Error:
            continue

    if pdf_sources:
        summary.append(
            f"Indexed PDFs ({total_chunks} chunks): {', '.join(sorted(pdf_sources))}"
        )
    else:
        summary.append("Indexed PDFs: None")

    return "\n".join(summary)


# --------------------------------------------------
# 5. CALCULATOR & SAFE MATH EVALUATOR TOOLS
# --------------------------------------------------

@tool("Research Calculator")
def calculator(operation: str, numbers: list[float]) -> str:
    """Perform list calculations: sum, average, maximum, or minimum."""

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


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_FUNCS = {
    "sqrt": math.sqrt,
    "pow": pow,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 170 else (_ for _ in ()).throw(ValueError("factorial arg out of range (0..170)")),
    "min": min,
    "max": max,
    "sum": sum,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
}

_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval_node(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTS:
            return _MATH_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_safe_eval_node(elt) for elt in node.elts]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Exponent too large (max |exponent| is 1000).")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _MATH_FUNCS or node.keywords:
            raise ValueError(f"Unsupported function call: {func_name}")
        args = [_safe_eval_node(arg) for arg in node.args]
        return _MATH_FUNCS[func_name](*args)
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


@tool("Evaluate Math Expression")
def evaluate_math(expression: str) -> str:
    """Safely evaluate mathematical expressions, formulas, percentages, trigonometry,
    logarithms, and statistics (e.g., '(2023 + 2024) / 2', 'sqrt(144) * pi', 'mean([10, 20, 30])')."""

    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval_node(parsed)
        return str(result)
    except Exception as e:
        return f"Math evaluation error: {str(e)}"


# --------------------------------------------------
# 6. WIKIPEDIA & ARXIV RESEARCH TOOLS
# --------------------------------------------------

@tool("Search Wikipedia")
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for encyclopedic facts, definitions, history, science,
    technology, and general-knowledge topics. Returns article titles, URLs, and summaries."""

    try:
        url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrlimit": 2,
                    "prop": "extracts|info",
                    "exintro": 1,
                    "exchars": 1800,
                    "explaintext": 1,
                    "inprop": "url",
                    "format": "json",
                }
            )
        )
        req = urllib.request.Request(url, headers=_HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        if not pages:
            return "No matching Wikipedia articles found."

        sections = []
        for page in sorted(pages.values(), key=lambda p: p.get("index", 99)):
            title = page.get("title", "Unknown")
            page_url = page.get("fullurl", "")
            extract = (page.get("extract") or "").strip()
            if extract:
                sections.append(
                    f"Title: {title}\nURL: {page_url}\nSummary:\n{extract}"
                )

        return "\n\n---\n\n".join(sections) if sections else "No readable Wikipedia summary found."

    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return f"Wikipedia lookup unavailable ({e}). Answer using local sources or verified knowledge."


@tool("Search ArXiv Papers")
def search_arxiv(query: str) -> str:
    """Search ArXiv for peer-reviewed preprints and academic research papers in
    computer science, AI, physics, mathematics, and engineering."""

    try:
        url = (
            "https://export.arxiv.org/api/query?"
            + urllib.parse.urlencode(
                {
                    "search_query": f"all:{query}",
                    "start": 0,
                    "max_results": 3,
                }
            )
        )
        req = urllib.request.Request(url, headers=_HTTP_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        if not entries:
            return "No matching ArXiv papers found."

        papers = []
        for idx, entry in enumerate(entries, start=1):
            title = " ".join((entry.findtext("a:title", default="", namespaces=ns)).split())
            published = entry.findtext("a:published", default="", namespaces=ns)[:10]
            link = entry.findtext("a:id", default="", namespaces=ns).strip()
            summary = " ".join((entry.findtext("a:summary", default="", namespaces=ns)).split())
            authors = [
                a.findtext("a:name", default="", namespaces=ns).strip()
                for a in entry.findall("a:author", ns)
            ]
            author_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")

            papers.append(
                f"Paper {idx}: {title}\n"
                f"Authors: {author_str}\n"
                f"Published: {published}\n"
                f"URL: {link}\n"
                f"Abstract: {summary[:550]}{'...' if len(summary) > 550 else ''}"
            )

        return "\n\n---\n\n".join(papers)

    except (urllib.error.URLError, TimeoutError, OSError, ET.ParseError) as e:
        return f"ArXiv search unavailable ({e}). Answer using local sources or verified knowledge."


# --------------------------------------------------
# REGISTER ALL CREWAI TOOLS
# --------------------------------------------------

RESEARCH_TOOLS = [
    list_knowledge_sources,
    search_research_documents,
    search_dataset,
    retrieve_information,
    evaluate_math,
    calculator,
    search_wikipedia,
    search_arxiv,
]
