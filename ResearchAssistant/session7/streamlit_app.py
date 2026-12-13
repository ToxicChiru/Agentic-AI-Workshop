
import sys
import os
import json
import time
import queue
import threading
import subprocess
from pathlib import Path
from contextlib import redirect_stdout


# ============================================================
# WORKER MODE
# The same file runs the CrewAI workflow in a separate process.
# ============================================================

def run_worker():

    import json
    import sys
    from contextlib import redirect_stdout

    from crewai import Task, Crew, Process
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
            "data": data
        }

        original_stdout.write(json.dumps(payload) + "\n")
        original_stdout.flush()

    class LogForwarder:

        def __init__(self):
            self.buffer = ""

        def write(self, text):
            self.buffer += text

            while "\n" in self.buffer:
                line, self.buffer = self.buffer.split("\n", 1)

                if line.strip():
                    emit("log", line.strip())

        def flush(self):
            if self.buffer.strip():
                emit("log", self.buffer.strip())
                self.buffer = ""

    def research_completed(output):
        emit(
            "research_completed",
            "Researcher Agent completed its task.",
            str(output)
        )

    def review_completed(output):
        emit(
            "review_completed",
            "Reviewer Agent completed its task.",
            str(output)
        )

    try:

        input_data = json.loads(sys.stdin.readline())
        topic = input_data["topic"]

        emit("started", "Research workflow started.")

        research_task = Task(
            description=(
                f"Research the following topic: {topic}\n\n"
                "Use the available PDF search, CSV search and "
                "calculator tools whenever relevant.\n"
                "Include document filenames and page numbers "
                "for document-based findings.\n"
                "Prepare a structured technical response with "
                "clear headings."
            ),
            expected_output=(
                "A structured research response containing "
                "technical explanations, key findings, "
                "applications and source information."
            ),
            agent=researcher,
            callback=research_completed
        )

        review_task = Task(
            description=(
                "Review the researcher's response carefully.\n\n"
                "Evaluate technical accuracy, clarity, "
                "completeness and relevance.\n"
                "Identify unsupported claims and missing details.\n"
                "Provide an improved final response while "
                "preserving useful technical information."
            ),
            expected_output=(
                "A reviewed and improved research response "
                "followed by a brief review summary."
            ),
            agent=reviewer,
            context=[research_task],
            callback=review_completed
        )

        crew = Crew(
            agents=[researcher, reviewer],
            tasks=[research_task, review_task],
            process=Process.sequential,
            verbose=True
        )

        emit("research_started", "Researcher Agent is working.")

        # Capture standard output and forward it as live events.
        with redirect_stdout(LogForwarder()):
            result = crew.kickoff()

        emit(
            "completed",
            "Research workflow completed successfully.",
            str(result)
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

    st.set_page_config(
        page_title="Agentic Research Assistant",
        page_icon="🔬",
        layout="wide"
    )

    # --------------------------------------------------------
    # SESSION STATE
    # --------------------------------------------------------

    defaults = {
        "history": [],
        "process": None,
        "event_queue": None,
        "logs": [],
        "research_output": "",
        "review_output": "",
        "final_output": "",
        "running": False,
        "start_time": None,
        "completed": False,
        "error": None,
        "stage": "Idle",
        "current_topic": ""
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # --------------------------------------------------------
    # READ OUTPUT FROM WORKER PROCESS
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
                    "message": line,
                    "data": None
                }

            event_queue.put(event)

        process.wait()

        event_queue.put({
            "event": "process_exit",
            "message": "Worker process exited.",
            "data": process.returncode
        })

    # --------------------------------------------------------
    # START RESEARCH
    # --------------------------------------------------------

    def start_research(topic):

        st.session_state.logs = []
        st.session_state.research_output = ""
        st.session_state.review_output = ""
        st.session_state.final_output = ""
        st.session_state.error = None
        st.session_state.completed = False
        st.session_state.running = True
        st.session_state.stage = "Starting workflow"
        st.session_state.start_time = time.time()
        st.session_state.current_topic = topic

        event_queue = queue.Queue()

        worker_path = Path(__file__).resolve()

        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(worker_path),
                "--worker"
            ],
            cwd=str(worker_path.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )

        process.stdin.write(
            json.dumps({"topic": topic}) + "\n"
        )
        process.stdin.flush()
        process.stdin.close()

        st.session_state.process = process
        st.session_state.event_queue = event_queue

        reader = threading.Thread(
            target=read_process_output,
            args=(process, event_queue),
            daemon=True
        )

        reader.start()

    # --------------------------------------------------------
    # STOP RESEARCH
    # --------------------------------------------------------

    def stop_research():

        process = st.session_state.process

        if process is not None and process.poll() is None:
            process.terminate()

        st.session_state.running = False
        st.session_state.stage = "Stopped by user"

        st.session_state.logs.append(
            "Research process stopped by user."
        )

    # --------------------------------------------------------
    # PROCESS EVENTS
    # --------------------------------------------------------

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

            elif event_type == "research_completed":

                st.session_state.research_output = data or ""
                st.session_state.stage = "Reviewer Agent"

            elif event_type == "review_completed":

                st.session_state.review_output = data or ""

            elif event_type == "completed":

                final_answer = data or ""

                st.session_state.final_output = final_answer
                st.session_state.completed = True
                st.session_state.running = False
                st.session_state.stage = "Completed"

                duration = int(
                    time.time() - st.session_state.start_time
                )

                st.session_state.history.append({
                    "question": st.session_state.current_topic,
                    "answer": final_answer,
                    "duration": duration
                })

            elif event_type == "error":

                st.session_state.error = message
                st.session_state.running = False
                st.session_state.stage = "Failed"

            elif event_type == "process_exit":

                if (
                    not st.session_state.completed
                    and not st.session_state.error
                    and st.session_state.running
                ):
                    st.session_state.running = False
                    st.session_state.stage = "Process ended unexpectedly"

            if message:
                st.session_state.logs.append(message)

    # --------------------------------------------------------
    # ESTIMATED REMAINING TIME
    # --------------------------------------------------------

    def estimate_remaining():

        history = st.session_state.history

        if not history:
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
    # APPLICATION HEADER
    # --------------------------------------------------------

    st.title("Agentic Research Assistant")

    st.write(
        "An automated multi-agent research system using "
        "CrewAI and a locally hosted Qwen3 LLM."
    )

    st.caption(
        "Workflow: Researcher Agent → Reviewer Agent"
    )

    st.divider()

    # --------------------------------------------------------
    # RESEARCH INPUT
    # --------------------------------------------------------

    st.subheader("Research Query")

    topic = st.text_area(
        "Enter your research question or topic:",
        height=110,
        placeholder=(
            "Example: Explain the applications of deep learning "
            "in medical image analysis."
        ),
        disabled=st.session_state.running
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        run_button = st.button(
            "Run Research",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.running
        )

    with col2:

        stop_button = st.button(
            "Stop Process",
            use_container_width=True,
            disabled=not st.session_state.running
        )

    if run_button:

        if topic.strip():

            start_research(topic.strip())
            st.rerun()

        else:

            st.warning("Please enter a research topic.")

    if stop_button:

        stop_research()
        st.rerun()

    st.divider()

    # --------------------------------------------------------
    # LIVE MONITORING PANEL
    # --------------------------------------------------------

    @st.fragment(run_every=1)
    def monitoring_panel():

        update_events()

        if (
            not st.session_state.running
            and not st.session_state.completed
            and not st.session_state.error
            and st.session_state.stage == "Idle"
        ):
            st.info("Enter a research topic and select Run Research.")
            return

        st.subheader("Execution Monitor")

        # Elapsed time
        if st.session_state.start_time is not None:

            elapsed = int(
                time.time() - st.session_state.start_time
            )

            minutes, seconds = divmod(elapsed, 60)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Elapsed Time",
                    f"{minutes:02d}:{seconds:02d}"
                )

            with col2:
                st.metric(
                    "Current Stage",
                    st.session_state.stage
                )

            with col3:

                remaining = estimate_remaining()

                if remaining is None:
                    remaining_text = "Estimating..."
                else:
                    remaining_text = f"~{remaining} sec"

                st.metric(
                    "Estimated Remaining",
                    remaining_text
                )

        # Progress bar: indicative stage-based progress
        if st.session_state.completed:
            progress = 100

        elif st.session_state.stage == "Reviewer Agent":
            progress = 70

        elif st.session_state.stage == "Researcher Agent":
            progress = 35

        elif st.session_state.running:
            progress = 10

        else:
            progress = 0

        st.progress(progress / 100)

        st.caption(
            f"Indicative workflow progress: {progress}%"
        )

        if st.session_state.running:

            st.info(
                f"Currently executing: {st.session_state.stage}"
            )

        elif st.session_state.completed:

            st.success("Research workflow completed.")

        elif st.session_state.error:

            st.error("Research workflow failed.")

        elif st.session_state.stage == "Stopped by user":

            st.warning("Research workflow was stopped.")

        # ----------------------------------------------------
        # INTERMEDIATE AGENT OUTPUTS
        # ----------------------------------------------------

        st.subheader("Intermediate Agent Results")

        with st.expander(
            "Researcher Agent Output",
            expanded=bool(st.session_state.research_output)
        ):

            if st.session_state.research_output:
                st.markdown(st.session_state.research_output)
            else:
                st.caption(
                    "Researcher output will appear here "
                    "after its task is completed."
                )

        with st.expander(
            "Reviewer Agent Output",
            expanded=bool(st.session_state.review_output)
        ):

            if st.session_state.review_output:
                st.markdown(st.session_state.review_output)
            else:
                st.caption(
                    "Reviewer output will appear here "
                    "after its task is completed."
                )

        # ----------------------------------------------------
        # LIVE EXECUTION LOGS
        # ----------------------------------------------------

        st.subheader("Execution Logs")

        if st.session_state.logs:

            log_text = "\n".join(
                st.session_state.logs[-150:]
            )

            st.code(
                log_text,
                language="text"
            )

        else:

            st.caption("Execution logs will appear here.")

        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        if st.session_state.completed:

            st.divider()

            st.subheader("Final Reviewed Research Response")

            st.markdown(st.session_state.final_output)

        if st.session_state.error:

            st.error(
                f"Error details: {st.session_state.error}"
            )

    monitoring_panel()

    # --------------------------------------------------------
    # RESEARCH HISTORY
    # --------------------------------------------------------

    st.divider()

    st.subheader("Research History")

    if st.session_state.history:

        for index, item in enumerate(
            reversed(st.session_state.history),
            start=1
        ):

            with st.expander(
                f"Research {index}: {item['question']}"
            ):

                st.markdown(item["answer"])

                st.caption(
                    f"Execution time: {item['duration']} seconds"
                )

    else:

        st.caption(
            "Completed research queries will appear here."
        )
