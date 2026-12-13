import csv
import html
import json
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


# ============================================================
# WORKER MODE
# Runs the CrewAI workflow in an isolated subprocess and streams
# structured JSON events back to the Streamlit UI.
# ============================================================

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences from CrewAI/Rich logs."""
    return ANSI_ESCAPE_RE.sub("", text)


def run_worker():
    from contextlib import redirect_stderr, redirect_stdout

    from crewai import Crew, Process, Task
    from crew_agents import researcher, reviewer

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    original_stdout = sys.stdout

    def emit(event, message, data=None):
        payload = {
            "event": event,
            "message": message,
            "data": data,
        }
        original_stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        original_stdout.flush()

    class LogForwarder:
        def __init__(self):
            self.buffer = ""

        def write(self, text):
            self.buffer += text
            while "\n" in self.buffer:
                line, self.buffer = self.buffer.split("\n", 1)
                cleaned = strip_ansi(line).strip()
                if cleaned:
                    self._inspect_line(cleaned)
                    emit("log", cleaned)

        def flush(self):
            if self.buffer.strip():
                cleaned = strip_ansi(self.buffer).strip()
                if cleaned:
                    self._inspect_line(cleaned)
                    emit("log", cleaned)
                self.buffer = ""

        @staticmethod
        def _inspect_line(cleaned: str):
            lower = cleaned.lower()
            if "using tool:" in lower or "tool:" in lower:
                emit("tool_activity", cleaned)
            elif "working agent:" in lower and "reviewer" in lower:
                emit("review_started", "Reviewer Agent is evaluating the draft.")

    def research_completed(output):
        emit(
            "research_completed",
            "Researcher Agent completed its draft.",
            str(output),
        )

    def review_completed(output):
        emit(
            "review_completed",
            "Reviewer Agent completed its critique.",
            str(output),
        )

    try:
        input_data = json.loads(sys.stdin.readline())
        topic = input_data["topic"]
        mode = input_data.get("mode", "full")
        focus = input_data.get("focus", "auto")
        conversation_context = input_data.get("history_context", "")

        focus_instruction = {
            "auto": (
                "Choose the best approach for this question:\n"
                "- If it asks about course notes, BCS502, or uploaded PDFs, use 'Search Research Documents'.\n"
                "- If it asks about the local CSV dataset, use 'Search Research Dataset' or 'Retrieve Dataset Topic'.\n"
                "- For math, formulas, percentages, or statistics, always use 'Evaluate Math Expression' or 'Research Calculator'.\n"
                "- For factual, historical, scientific, or general knowledge outside local files, use 'Search Wikipedia'.\n"
                "- For academic papers or recent ML/science research, use 'Search ArXiv Papers'.\n"
                "- For coding, debugging, logic, or conceptual explanations you already know well, answer directly and clearly without unnecessary tool calls."
            ),
            "local": (
                "Prioritize local sources ('List Knowledge Base Sources', 'Search Research Documents', "
                "'Search Research Dataset', and 'Retrieve Dataset Topic'), and cite exact filenames and page numbers."
            ),
            "web": (
                "Prioritize external encyclopedic and academic lookup ('Search Wikipedia' and 'Search ArXiv Papers') "
                "and cite article titles/URLs in your answer."
            ),
            "math": (
                "Break the quantitative problem into clear steps and verify every calculation with "
                "'Evaluate Math Expression' or 'Research Calculator'."
            ),
        }.get(focus, "Use the most relevant tools or direct reasoning to answer accurately.")

        context_block = (
            f"\nRecent Conversation Context (use only if the current question is a follow-up):\n{conversation_context}\n"
            if conversation_context
            else ""
        )

        emit("started", "Research workflow initialized.")

        research_task = Task(
            description=(
                f"User Question: {topic}\n"
                f"{context_block}\n"
                f"Strategy:\n{focus_instruction}\n\n"
                "Requirements:\n"
                "- Answer the exact question directly, thoroughly, and clearly.\n"
                "- Include code examples, formulas, or structured headings whenever helpful.\n"
                "- Cite filenames/pages for PDF findings or titles/URLs for Wikipedia/ArXiv findings.\n"
                "- Never invent citations, dataset rows, or computed numbers."
            ),
            expected_output=(
                "A clear, comprehensive, accurate answer tailored to the user's question, "
                "with verified calculations, examples, or citations where applicable."
            ),
            agent=researcher,
            callback=research_completed,
        )

        agents = [researcher]
        tasks = [research_task]

        if mode == "full":
            review_task = Task(
                description=(
                    f"Original User Question: {topic}\n\n"
                    "Review and refine the researcher's draft:\n"
                    "1. Verify that the response directly answers the exact question upfront.\n"
                    "2. Check technical accuracy, logic, code syntax, math, and citations.\n"
                    "3. Remove any unsupported claims, fluff, or robotic meta-commentary.\n"
                    "4. Output the polished final answer ready for the user."
                ),
                expected_output=(
                    "A crisp, verified, well-formatted final answer starting directly with the solution."
                ),
                agent=reviewer,
                context=[research_task],
                callback=review_completed,
            )
            agents.append(reviewer)
            tasks.append(review_task)

        crew = Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=True,
        )

        emit("research_started", "Researcher Agent is investigating the topic.")

        forwarder = LogForwarder()
        with redirect_stdout(forwarder), redirect_stderr(forwarder):
            result = crew.kickoff()
        forwarder.flush()

        emit(
            "completed",
            "Research workflow completed successfully.",
            str(result),
        )

    except Exception as error:
        emit("error", str(error))


# ============================================================
# STREAMLIT APPLICATION MODE
# ============================================================

if "--worker" in sys.argv:
    run_worker()

else:
    import streamlit as st

    BASE_DIR = Path(__file__).parent

    st.set_page_config(
        page_title="Agentic Research Assistant",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --------------------------------------------------------
    # CUSTOM STYLING (THEME-ADAPTIVE DARK & LIGHT SUPPORT)
    # --------------------------------------------------------

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.14), rgba(139, 92, 246, 0.14));
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.15rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }
        .hero-subtitle {
            margin: 0;
            opacity: 0.85;
            font-size: 0.96rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }
        .pill-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(128, 128, 128, 0.14);
            border: 1px solid rgba(128, 128, 128, 0.22);
        }
        .pill-online {
            background: rgba(16, 185, 129, 0.15);
            border-color: rgba(16, 185, 129, 0.4);
            color: #10b981;
        }
        .pill-offline {
            background: rgba(239, 68, 68, 0.15);
            border-color: rgba(239, 68, 68, 0.4);
            color: #ef4444;
        }
        .stepper-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.65rem;
            margin: 0.75rem 0 1rem 0;
        }
        .step-card {
            border-radius: 12px;
            padding: 0.7rem 0.85rem;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background: rgba(128, 128, 128, 0.06);
            transition: all 0.25s ease;
        }
        .step-active {
            border-color: #3b82f6;
            background: rgba(59, 130, 246, 0.12);
            box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.25);
        }
        .step-done {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.1);
        }
        .step-error {
            border-color: rgba(239, 68, 68, 0.5);
            background: rgba(239, 68, 68, 0.1);
        }
        .step-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            margin-bottom: 0.2rem;
        }
        .step-title {
            font-size: 0.9rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #3b82f6;
            display: inline-block;
            animation: pulseGlow 1.3s infinite ease-in-out;
        }
        @keyframes pulseGlow {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.4; transform: scale(1.35); }
        }
        .activity-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.8rem;
            border-radius: 8px;
            font-size: 0.83rem;
            background: rgba(139, 92, 246, 0.12);
            border: 1px solid rgba(139, 92, 246, 0.32);
            margin-bottom: 0.75rem;
        }
        .empty-state-box {
            border: 1px dashed rgba(128, 128, 128, 0.35);
            border-radius: 14px;
            padding: 2rem 1.5rem;
            text-align: center;
            opacity: 0.88;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # SYSTEM HEALTH & KNOWLEDGE BASE INSPECTION
    # --------------------------------------------------------

    def inspect_system_health() -> dict:
        health = {
            "ollama_online": False,
            "models": [],
            "csv_count": 0,
            "pdf_chunks": 0,
            "db_source": "None",
        }

        try:
            with urllib.request.urlopen(
                "http://localhost:11434/api/tags", timeout=1.2
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                health["ollama_online"] = True
                health["models"] = [
                    m.get("name", "") for m in data.get("models", [])
                ]
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            health["ollama_online"] = False

        csv_path = BASE_DIR / "data" / "research_data.csv"
        if csv_path.exists():
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    health["csv_count"] = sum(1 for _ in csv.DictReader(f))
            except OSError:
                pass

        active_sources = []
        for label, db_dir in [
            ("session7/vector_db", BASE_DIR / "vector_db"),
            ("session6/vector_db", BASE_DIR.parent / "session6" / "vector_db"),
        ]:
            sqlite_path = db_dir / "chroma.sqlite3"
            if sqlite_path.exists():
                try:
                    conn = sqlite3.connect(str(sqlite_path))
                    cur = conn.cursor()
                    cur.execute("SELECT COUNT(*) FROM embeddings")
                    count = cur.fetchone()[0]
                    conn.close()
                    if count > 0:
                        health["pdf_chunks"] += count
                        active_sources.append(label)
                except sqlite3.Error:
                    pass
        if active_sources:
            health["db_source"] = ", ".join(active_sources)

        return health

    # --------------------------------------------------------
    # SESSION STATE
    # --------------------------------------------------------

    defaults = {
        "history": [],
        "process": None,
        "event_queue": None,
        "logs": [],
        "tool_events": [],
        "research_output": "",
        "review_output": "",
        "final_output": "",
        "running": False,
        "start_time": None,
        "end_time": None,
        "completed": False,
        "error": None,
        "stage": "Idle",
        "current_topic": "",
        "current_mode": "full",
        "topic_input": "",
        "selected_history_idx": None,
        "system_health": None,
        "toasted_stages": set(),
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.system_health is None:
        st.session_state.system_health = inspect_system_health()

    # --------------------------------------------------------
    # WORKER OUTPUT READER
    # --------------------------------------------------------

    def read_process_output(process, event_queue):
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                event = {
                    "event": "log",
                    "message": strip_ansi(line),
                    "data": None,
                }
            event_queue.put(event)

        process.wait()
        event_queue.put(
            {
                "event": "process_exit",
                "message": "Worker process exited.",
                "data": process.returncode,
            }
        )

    # --------------------------------------------------------
    # START / STOP / LOAD WORKFLOWS
    # --------------------------------------------------------

    def start_research(topic: str, mode: str, focus: str, use_memory: bool = True):
        st.session_state.logs = []
        st.session_state.tool_events = []
        st.session_state.research_output = ""
        st.session_state.review_output = ""
        st.session_state.final_output = ""
        st.session_state.error = None
        st.session_state.completed = False
        st.session_state.running = True
        st.session_state.stage = "Starting workflow"
        st.session_state.start_time = time.time()
        st.session_state.end_time = None
        st.session_state.current_topic = topic
        st.session_state.current_mode = mode
        st.session_state.selected_history_idx = None
        st.session_state.toasted_stages = set()

        history_context = ""
        if use_memory and st.session_state.history:
            recent = st.session_state.history[-3:]
            history_context = "\n\n".join(
                f"Previous Q: {h['question']}\nPrevious A (summary): {h['answer'][:500]}"
                for h in recent
            )

        event_queue = queue.Queue()
        worker_path = Path(__file__).resolve()

        process = subprocess.Popen(
            [sys.executable, "-u", str(worker_path), "--worker"],
            cwd=str(worker_path.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        process.stdin.write(
            json.dumps(
                {
                    "topic": topic,
                    "mode": mode,
                    "focus": focus,
                    "history_context": history_context,
                }
            )
            + "\n"
        )
        process.stdin.flush()
        process.stdin.close()

        st.session_state.process = process
        st.session_state.event_queue = event_queue

        reader = threading.Thread(
            target=read_process_output,
            args=(process, event_queue),
            daemon=True,
        )
        reader.start()

    def stop_research():
        process = st.session_state.process
        if process is not None and process.poll() is None:
            process.terminate()
        st.session_state.running = False
        st.session_state.end_time = time.time()
        st.session_state.stage = "Stopped by user"
        st.session_state.logs.append("Research process stopped by user.")

    def set_example_topic(example_text: str):
        st.session_state.topic_input = example_text

    def load_history_item(idx: int):
        item = st.session_state.history[idx]
        st.session_state.selected_history_idx = idx
        st.session_state.current_topic = item["question"]
        st.session_state.research_output = item.get("research_output", "")
        st.session_state.review_output = item.get("review_output", "")
        st.session_state.final_output = item["answer"]
        st.session_state.current_mode = item.get("mode", "full")
        st.session_state.completed = True
        st.session_state.error = None
        st.session_state.running = False
        st.session_state.stage = "Completed"

    def update_events():
        event_queue = st.session_state.event_queue
        if event_queue is None:
            return

        while True:
            try:
                event = event_queue.get_nowait()
            except queue.Empty:
                break

            event_type = event.get("event")
            message = event.get("message", "")
            data = event.get("data")

            if event_type == "started":
                st.session_state.stage = "Workflow started"

            elif event_type == "research_started":
                st.session_state.stage = "Researcher Agent"

            elif event_type == "tool_activity":
                st.session_state.tool_events.append(message)

            elif event_type == "research_completed":
                st.session_state.research_output = data or ""
                if st.session_state.current_mode == "full":
                    st.session_state.stage = "Reviewer Agent"
                if "research" not in st.session_state.toasted_stages:
                    st.session_state.toasted_stages.add("research")
                    st.toast("Researcher Agent finished drafting!", icon="🧪")

            elif event_type == "review_started":
                st.session_state.stage = "Reviewer Agent"

            elif event_type == "review_completed":
                st.session_state.review_output = data or ""
                if "review" not in st.session_state.toasted_stages:
                    st.session_state.toasted_stages.add("review")
                    st.toast("Reviewer Agent completed critique!", icon="🧐")

            elif event_type == "completed":
                final_answer = data or ""
                end_ts = time.time()
                duration = max(1, int(end_ts - st.session_state.start_time))

                st.session_state.final_output = final_answer
                st.session_state.completed = True
                st.session_state.running = False
                st.session_state.end_time = end_ts
                st.session_state.stage = "Completed"

                st.session_state.history.append(
                    {
                        "question": st.session_state.current_topic,
                        "answer": final_answer,
                        "research_output": st.session_state.research_output,
                        "review_output": st.session_state.review_output,
                        "mode": st.session_state.current_mode,
                        "duration": duration,
                        "timestamp": time.strftime("%H:%M:%S"),
                    }
                )
                if "completed" not in st.session_state.toasted_stages:
                    st.session_state.toasted_stages.add("completed")
                    st.toast(f"Research complete in {duration}s!", icon="✅")

            elif event_type == "error":
                st.session_state.error = message
                st.session_state.running = False
                st.session_state.end_time = time.time()
                st.session_state.stage = "Failed"
                st.toast("Workflow encountered an error.", icon="⚠️")

            elif event_type == "process_exit":
                if (
                    not st.session_state.completed
                    and not st.session_state.error
                    and st.session_state.running
                ):
                    st.session_state.running = False
                    st.session_state.end_time = time.time()
                    st.session_state.stage = "Process ended unexpectedly"

            if message and event_type != "tool_activity":
                st.session_state.logs.append(message)

    def estimate_remaining():
        history = st.session_state.history
        if not history or st.session_state.start_time is None:
            return None
        durations = [
            item["duration"]
            for item in history
            if item.get("duration") is not None
        ]
        if not durations:
            return None
        average_duration = sum(durations) / len(durations)
        elapsed = time.time() - st.session_state.start_time
        return max(0, int(average_duration - elapsed))

    # --------------------------------------------------------
    # SIDEBAR: ENVIRONMENT, CONTROLS & HISTORY
    # --------------------------------------------------------

    with st.sidebar:
        st.header("⚙️ Research Studio")

        health = st.session_state.system_health
        if health["ollama_online"]:
            st.success("Ollama Server: Online", icon="🟢")
        else:
            st.error("Ollama Server: Offline", icon="🔴")
            st.caption("Start Ollama with `ollama serve` or open the Ollama app.")

        col_h1, col_h2 = st.columns(2)
        with col_h1:
            st.metric("PDF Chunks", health["pdf_chunks"])
        with col_h2:
            st.metric("CSV Records", health["csv_count"])

        if health["models"]:
            st.caption("Loaded models: " + ", ".join(f"`{m}`" for m in health["models"][:4]))
        if health["db_source"] != "None":
            st.caption(f"Vector index: `{health['db_source']}`")

        if st.button("Refresh System Status", icon="🔄", width="stretch"):
            st.session_state.system_health = inspect_system_health()
            st.rerun()

        st.divider()
        st.subheader("Workflow Options")

        mode_label = st.radio(
            "Pipeline Mode",
            options=["Full Review (Researcher → Reviewer)", "Quick Draft (Researcher Only)"],
            index=0,
            disabled=st.session_state.running,
            help="Full Review runs two agents sequentially for verified quality; Quick Draft is ~2x faster.",
        )
        selected_mode = "full" if mode_label.startswith("Full") else "fast"

        focus_label = st.selectbox(
            "Research Strategy",
            options=[
                "Smart Auto (All 8 Tools + Direct)",
                "Local Knowledge Base (PDFs & CSV)",
                "Academic & Web (ArXiv + Wikipedia)",
                "Math & Quantitative",
            ],
            index=0,
            disabled=st.session_state.running,
        )
        selected_focus = (
            "local"
            if "Local" in focus_label
            else "web"
            if "Academic" in focus_label
            else "math"
            if "Math" in focus_label
            else "auto"
        )

        use_memory = st.toggle(
            "Conversation Memory (Follow-ups)",
            value=True,
            disabled=st.session_state.running,
            help="Shares recent Q&A turns with the agent so you can ask follow-up questions.",
        )
        show_raw_logs = st.toggle("Show full raw logs", value=True)

        st.divider()
        st.subheader("Add Knowledge (PDFs)")
        uploaded_pdfs = st.file_uploader(
            "Upload PDFs to ask questions about them",
            type=["pdf"],
            accept_multiple_files=True,
            disabled=st.session_state.running,
        )
        if uploaded_pdfs and st.button(
            "Index Uploaded PDFs",
            icon="📥",
            width="stretch",
            disabled=st.session_state.running,
        ):
            if not st.session_state.system_health["ollama_online"]:
                st.session_state.system_health = inspect_system_health()
            if not st.session_state.system_health["ollama_online"]:
                st.error("Start Ollama first (`nomic-embed-text` is needed to index PDFs).")
            else:
                from crew_tools import DOCUMENTS_DIR, index_uploaded_pdfs

                DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
                saved_paths = []
                for uploaded in uploaded_pdfs:
                    dest = DOCUMENTS_DIR / uploaded.name
                    dest.write_bytes(uploaded.getvalue())
                    saved_paths.append(dest)
                with st.spinner(f"Indexing {len(saved_paths)} PDF(s) into ChromaDB..."):
                    n_files, n_pages, n_chunks = index_uploaded_pdfs(saved_paths)
                st.session_state.system_health = inspect_system_health()
                st.success(f"Indexed {n_files} file(s), {n_pages} pages, {n_chunks} chunks!")
                st.rerun()

        st.divider()
        st.subheader("Session History")

        if st.session_state.history:
            for rev_idx, item in enumerate(reversed(st.session_state.history)):
                orig_idx = len(st.session_state.history) - 1 - rev_idx
                short_q = (
                    item["question"][:42] + "..."
                    if len(item["question"]) > 42
                    else item["question"]
                )
                st.button(
                    f"📄 {short_q} ({item['duration']}s)",
                    key=f"hist_btn_{orig_idx}",
                    width="stretch",
                    disabled=st.session_state.running,
                    on_click=load_history_item,
                    args=(orig_idx,),
                )

            if st.button(
                "Clear History",
                icon="🗑️",
                width="stretch",
                disabled=st.session_state.running,
            ):
                st.session_state.history = []
                st.session_state.selected_history_idx = None
                st.rerun()
        else:
            st.caption("Completed queries will appear here for 1-click reload.")

    # --------------------------------------------------------
    # HERO HEADER
    # --------------------------------------------------------

    ollama_pill = (
        '<span class="pill-badge pill-online">● Ollama Ready</span>'
        if health["ollama_online"]
        else '<span class="pill-badge pill-offline">● Ollama Offline</span>'
    )
    workflow_label = (
        "Researcher → Reviewer"
        if selected_mode == "full"
        else "Researcher (Quick Draft)"
    )

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🔬 Agentic Research Assistant</div>
            <p class="hero-subtitle">
                Multi-agent research &amp; verification powered by <strong>CrewAI</strong>,
                local <strong>Qwen3:4b</strong>, and semantic <strong>ChromaDB</strong> retrieval.
            </p>
            <div class="badge-row">
                {ollama_pill}
                <span class="pill-badge">🤖 {workflow_label}</span>
                <span class="pill-badge">📚 {health['pdf_chunks']} PDF Chunks</span>
                <span class="pill-badge">📊 {health['csv_count']} Dataset Rows</span>
                <span class="pill-badge">🌐 Wiki &amp; ArXiv</span>
                <span class="pill-badge">🧮 Safe Math AST</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # QUERY COMPOSER & QUICK-START PROMPTS
    # --------------------------------------------------------

    st.subheader("Ask Anything")

    examples = [
        (
            "📡 Course PDFs",
            "Explain the five components of a data communication system and the three modes of data flow with examples from the BCS502 PDFs.",
        ),
        (
            "📊 Dataset + Math",
            "Search the research dataset for Artificial Intelligence topics and calculate the average publication year.",
        ),
        (
            "🌐 Science & ArXiv",
            "Explain how Transformer self-attention works using Wikipedia and list recent ArXiv papers on Retrieval-Augmented Generation.",
        ),
        (
            "💻 Coding & Algorithms",
            "Write a clean Python implementation of Dijkstra's shortest path algorithm and explain its time complexity.",
        ),
    ]

    ex_cols = st.columns(len(examples))
    for col, (label, prompt_text) in zip(ex_cols, examples):
        with col:
            st.button(
                label,
                width="stretch",
                disabled=st.session_state.running,
                on_click=set_example_topic,
                args=(prompt_text,),
                help=prompt_text,
            )

    topic = st.text_area(
        "Enter your research question or topic:",
        key="topic_input",
        height=115,
        placeholder="Ask anything about the BCS502 PDFs, research_data.csv, or numerical calculations...",
        disabled=st.session_state.running,
        label_visibility="collapsed",
    )

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        run_button = st.button(
            "🚀 Run Research",
            type="primary",
            width="stretch",
            disabled=st.session_state.running,
        )
    with ctrl_col2:
        stop_button = st.button(
            "⏹ Stop Process",
            width="stretch",
            disabled=not st.session_state.running,
        )

    if run_button:
        if topic.strip():
            if not st.session_state.system_health["ollama_online"]:
                st.session_state.system_health = inspect_system_health()
            if not st.session_state.system_health["ollama_online"]:
                st.error(
                    "Cannot reach Ollama at `http://localhost:11434`. Please start Ollama first, then click **Run Research**."
                )
            else:
                start_research(topic.strip(), selected_mode, selected_focus, use_memory)
                st.rerun()
        else:
            st.warning("Please enter a research topic or pick an example prompt above.")

    if stop_button:
        stop_research()
        st.rerun()

    st.divider()

    # --------------------------------------------------------
    # LIVE EXECUTION MONITOR & TABBED RESULTS
    # --------------------------------------------------------

    def render_stepper(stage: str, mode: str, running: bool, completed: bool, error: str | None):
        steps = [
            ("Step 1", "Initialize"),
            ("Step 2", "Researcher Agent"),
            ("Step 3", "Reviewer Agent" if mode == "full" else "Skipped (Fast)"),
            ("Step 4", "Final Report"),
        ]

        if error:
            current_idx = 1 if stage in ("Starting workflow", "Workflow started", "Researcher Agent") else 2
        elif completed:
            current_idx = 4
        elif stage == "Reviewer Agent":
            current_idx = 2
        elif stage == "Researcher Agent":
            current_idx = 1
        elif running:
            current_idx = 0
        else:
            current_idx = -1

        cards_html = []
        for idx, (label, title) in enumerate(steps):
            cls = "step-card"
            icon = "○"
            if error and idx == current_idx:
                cls += " step-error"
                icon = "✕"
            elif idx < current_idx or completed:
                cls += " step-done"
                icon = "✓"
            elif running and idx == current_idx:
                cls += " step-active"
                icon = '<span class="pulse-dot"></span>'
            cards_html.append(
                f'<div class="{cls}">'
                f'<div class="step-label">{label}</div>'
                f'<div class="step-title">{icon} {html.escape(title)}</div>'
                f"</div>"
            )

        st.markdown(
            f'<div class="stepper-grid">{"".join(cards_html)}</div>',
            unsafe_allow_html=True,
        )

    @st.fragment(run_every=1)
    def monitoring_panel():
        update_events()

        if (
            not st.session_state.running
            and not st.session_state.completed
            and not st.session_state.error
            and st.session_state.stage == "Idle"
        ):
            st.markdown(
                """
                <div class="empty-state-box">
                    <h4 style="margin:0 0 0.4rem 0;">Ready to Research</h4>
                    <p style="margin:0; font-size:0.92rem;">
                        Choose a quick-start prompt above or type your own question, then click
                        <strong>Run Research</strong> to watch the agents collaborate in real time.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        st.subheader("Live Execution Monitor")

        if st.session_state.start_time is not None:
            ref_end = st.session_state.end_time or time.time()
            elapsed = max(0, int(ref_end - st.session_state.start_time))
            minutes, seconds = divmod(elapsed, 60)

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Elapsed Time", f"{minutes:02d}:{seconds:02d}")
            with m2:
                st.metric("Current Stage", st.session_state.stage)
            with m3:
                if st.session_state.completed:
                    rem_text = "Done"
                else:
                    remaining = estimate_remaining()
                    rem_text = "Estimating..." if remaining is None else f"~{remaining} sec"
                st.metric("Estimated Remaining", rem_text)

        render_stepper(
            st.session_state.stage,
            st.session_state.current_mode,
            st.session_state.running,
            st.session_state.completed,
            st.session_state.error,
        )

        if st.session_state.completed:
            progress = 100
        elif st.session_state.stage == "Reviewer Agent":
            progress = 72
        elif st.session_state.stage == "Researcher Agent":
            progress = 38
        elif st.session_state.running:
            progress = 12
        else:
            progress = 0

        st.progress(progress / 100)

        if st.session_state.tool_events and st.session_state.running:
            latest_tool = html.escape(st.session_state.tool_events[-1][:110])
            st.markdown(
                f'<div class="activity-chip">🛠️ <strong>Latest Tool Activity:</strong> {latest_tool}</div>',
                unsafe_allow_html=True,
            )

        if st.session_state.error:
            st.error(f"Research workflow failed: {st.session_state.error}")
        elif st.session_state.stage == "Stopped by user":
            st.warning("Research workflow was stopped by user.")

        # ----------------------------------------------------
        # TABBED RESULTS & LIVE LOGS
        # ----------------------------------------------------

        tab_final, tab_researcher, tab_reviewer, tab_logs = st.tabs(
            [
                "✨ Final Report",
                "🧪 Researcher Draft",
                "🧐 Reviewer Critique",
                f"📜 Live Logs ({len(st.session_state.logs)})",
            ]
        )

        with tab_final:
            if st.session_state.completed and st.session_state.final_output:
                dl_col1, dl_col2 = st.columns([4, 1])
                with dl_col1:
                    st.caption(f"Query: **{st.session_state.current_topic}**")
                with dl_col2:
                    markdown_export = (
                        f"# Research Report\n\n"
                        f"**Query:** {st.session_state.current_topic}\n\n"
                        f"---\n\n"
                        f"{st.session_state.final_output}\n"
                    )
                    st.download_button(
                        "⬇️ Export .md",
                        data=markdown_export,
                        file_name="research_report.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                st.markdown(st.session_state.final_output)
            elif st.session_state.running:
                st.info("Agents are working on your final verified report...")
            else:
                st.caption("No final report yet.")

        with tab_researcher:
            if st.session_state.research_output:
                st.markdown(st.session_state.research_output)
            elif st.session_state.running:
                st.caption("Researcher Agent is gathering evidence...")
            else:
                st.caption("Researcher draft will appear here.")

        with tab_reviewer:
            if st.session_state.current_mode == "fast":
                st.info("Quick Draft mode skips the Reviewer Agent.")
            elif st.session_state.review_output:
                st.markdown(st.session_state.review_output)
            elif st.session_state.running:
                st.caption("Reviewer Agent will evaluate the draft once ready...")
            else:
                st.caption("Reviewer critique will appear here.")

        with tab_logs:
            if st.session_state.logs:
                visible_logs = (
                    st.session_state.logs[-200:]
                    if show_raw_logs
                    else [
                        line
                        for line in st.session_state.logs
                        if any(
                            k in line.lower()
                            for k in ("started", "completed", "agent", "tool", "error", "stopped")
                        )
                    ][-80:]
                )
                st.code("\n".join(visible_logs), language="text")
            else:
                st.caption("Execution logs will stream here as soon as a run starts.")

    monitoring_panel()
