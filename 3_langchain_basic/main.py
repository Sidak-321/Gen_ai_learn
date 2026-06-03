from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} simply."
)

parser = StrOutputParser()

chain = prompt | model | parser

response = chain.invoke(
    {"topic": "RAG"}
)

print(response)