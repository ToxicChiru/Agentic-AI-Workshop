
from crewai import LLM

# Connect CrewAI to the local Ollama model
llm = LLM(
    model="qwen3:4b",
    custom_openai=True,
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0
)

# Send a test question
response = llm.call(
    messages=[
        {
            "role": "user",
            "content": "Explain the difference between a researcher agent and a reviewer agent in two sentences."
        }
    ]
)

print("\nCrewAI + Ollama connection successful!")
print("\nResponse:")
print(response)
