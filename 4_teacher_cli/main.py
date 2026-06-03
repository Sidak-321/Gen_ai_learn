from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Load env variables
load_dotenv()

# Create model
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# Create prompt
prompt = ChatPromptTemplate.from_template(
    """
You are a teacher.

Respond ONLY in valid JSON format.

Format:
{{
    "summary": "short summary here",
    "key_points": [
        "point 1",
        "point 2",
        "point 3",
        "point 4",
        "point 5"
    ],
    "quiz_questions": [
        "question 1",
        "question 2",
        "question 3"
    ]
}}

Topic: {topic}
"""
)

# Create parser
parser = JsonOutputParser()

# Create chain
chain = prompt | model | parser

# User input
user_topic = input("Enter topic: ")

# Invoke chain
response = chain.invoke(
    {
        "topic": user_topic
    }
)

# Parsed JSON output
print("\nSummary:\n")
print(response["summary"])

print("\nKey Points:\n")
for point in response["key_points"]:
    print("-", point)

print("\nQuiz Questions:\n")
for question in response["quiz_questions"]:
    print("-", question)