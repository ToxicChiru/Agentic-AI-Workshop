
from crew_tools import (
    search_research_documents,
    search_dataset,
    retrieve_information,
    calculator
)

print("\nTEST 1: PDF DOCUMENT SEARCH")
print("=" * 50)

result = search_research_documents.run(
    "deep learning applications in medical imaging"
)
print(result)


print("\nTEST 2: CSV DATASET SEARCH")
print("=" * 50)

result = search_dataset.run("Artificial Intelligence")
print(result)


print("\nTEST 3: CSV TOPIC RETRIEVAL")
print("=" * 50)

result = retrieve_information.run("CNN")
print(result)


print("\nTEST 4: CALCULATOR")
print("=" * 50)

result = calculator.run(
    operation="average",
    numbers=[10, 20, 30, 40]
)

print(result)
