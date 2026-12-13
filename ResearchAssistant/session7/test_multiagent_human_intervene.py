
from crewai import Task, Crew, Process

from crew_agents import researcher, reviewer


# --------------------------------------------------
# FUNCTION TO EXECUTE THE MULTI-AGENT WORKFLOW
# --------------------------------------------------

def run_crew(topic):

    research_task = Task(
        description=(
            f"Research the following topic: {topic}\n\n"
            "Explain the fundamental concepts, working principles, "
            "important applications and relevant technical aspects. "
            "Organise the answer using clear headings."
        ),
        expected_output=(
            "A structured research response with an introduction, "
            "technical explanation, key concepts and applications."
        ),
        agent=researcher
    )

    review_task = Task(
        description=(
            "Review the researcher's response for accuracy, clarity, "
            "completeness and relevance.\n"
            "Identify unsupported statements and missing details.\n"
            "Provide an improved version of the response."
        ),
        expected_output=(
            "An improved research response followed by a brief "
            "review of corrections and identified gaps."
        ),
        agent=reviewer,
        context=[research_task]
    )

    research_crew = Crew(
        agents=[researcher, reviewer],
        tasks=[research_task, review_task],
        process=Process.sequential,
        verbose=True
    )

    return research_crew.kickoff()


# --------------------------------------------------
# HUMAN APPROVAL WORKFLOW
# --------------------------------------------------

topic = input("\nEnter a research topic: ")

maximum_attempts = 3
approved = False

for attempt in range(1, maximum_attempts + 1):

    print("\n" + "=" * 60)
    print(f"RESEARCH ATTEMPT {attempt}")
    print("=" * 60)

    result = run_crew(topic)

    print("\n" + "=" * 60)
    print("REVIEWED RESEARCH RESPONSE")
    print("=" * 60)

    print(result)

    print("\n" + "=" * 60)
    print("HUMAN APPROVAL REQUIRED")
    print("=" * 60)

    decision = input(
        "\nApprove this response? (yes/no): "
    ).strip().lower()

    if decision in ["yes", "y"]:

        approved = True

        print("\nResponse approved by the human reviewer.")

        break

    else:

        if attempt < maximum_attempts:

            feedback = input(
                "\nEnter feedback for improvement: "
            )

            topic = (
                topic
                + "\n\nHuman reviewer feedback: "
                + feedback
            )

            print("\nSending feedback for another research cycle...")

        else:

            print("\nMaximum attempts reached.")
            print("Response was not approved.")


# --------------------------------------------------
# FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 60)

if approved:
    print("WORKFLOW COMPLETED: APPROVED")
else:
    print("WORKFLOW COMPLETED: NOT APPROVED")

print("=" * 60)
