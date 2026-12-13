
from crewai import Task, Crew, Process

from crew_agents import researcher, reviewer


# --------------------------------------------------
# 1. RESEARCH TASK
# --------------------------------------------------

research_task = Task(
    description=(
        "Research the following topic: {topic}\n\n"
        "Explain the fundamental concepts, working principles, "
        "important applications and relevant technical aspects. "
        "Organise the answer using clear headings."
    ),
    expected_output=(
        "A structured research response containing an introduction, "
        "technical explanation, key concepts and applications."
    ),
    agent=researcher
)


# --------------------------------------------------
# 2. REVIEW TASK
# --------------------------------------------------

review_task = Task(
    description=(
        "Carefully review the researcher's response.\n\n"
        "Evaluate its technical accuracy, clarity, completeness "
        "and relevance to the topic.\n\n"
        "Identify any unsupported statements or missing details. "
        "Provide an improved version of the response."
    ),
    expected_output=(
        "A reviewed and improved research response, followed by "
        "a brief review identifying important corrections or gaps."
    ),
    agent=reviewer,
    context=[research_task]
)


# --------------------------------------------------
# 3. CREATE THE MULTI-AGENT CREW
# --------------------------------------------------

research_crew = Crew(
    agents=[researcher, reviewer],
    tasks=[research_task, review_task],
    process=Process.sequential,
    verbose=True
)


# --------------------------------------------------
# 4. EXECUTE THE WORKFLOW
# --------------------------------------------------

topic = input("\nEnter a research topic: ")

result = research_crew.kickoff(
    inputs={"topic": topic}
)


# --------------------------------------------------
# 5. DISPLAY THE FINAL RESULT
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL REVIEWED RESEARCH RESPONSE")
print("=" * 60)

print(result)
