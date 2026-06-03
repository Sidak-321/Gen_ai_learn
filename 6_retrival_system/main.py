from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_chroma import Chroma


# -----------------------------------
# STEP 1 — Load Environment Variables
# -----------------------------------

load_dotenv()


# -----------------------------------
# STEP 2 — Long Article
# -----------------------------------

text = """
LangChain is a framework for building applications powered by large language models.

It helps developers create:
- chatbots
- retrieval systems
- AI agents
- RAG applications

Retrieval-Augmented Generation (RAG) combines:
1. retrieval systems
2. language models

Chunking is used to split large documents into smaller meaningful sections.

Embeddings convert text into numerical vectors.

Vector databases store embeddings and perform semantic search.

Chroma is a lightweight vector database used in many AI applications.

RecursiveCharacterTextSplitter intelligently splits text while preserving meaning.
"""


# -----------------------------------
# STEP 3 — Create Text Splitter
# -----------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=30
)


# -----------------------------------
# STEP 4 — Split Into Chunks
# -----------------------------------

chunks = splitter.split_text(text)


# -----------------------------------
# STEP 5 — View Chunks
# -----------------------------------

print("\n========== GENERATED CHUNKS ==========\n")

for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}")
    print("-" * 40)
    print(chunk)
    print()


# -----------------------------------
# STEP 6 — Create Embedding Model
# -----------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# -----------------------------------
# STEP 7 — Store Chunks in Chroma
# -----------------------------------

vector_store = Chroma.from_texts(
    texts=chunks,
    embedding=embeddings,
    persist_directory="./chroma_langchain_db"
)


# -----------------------------------
# STEP 8 — User Query
# -----------------------------------

query = "What is RAG?"


# -----------------------------------
# STEP 9 — Similarity Search
# -----------------------------------

results = vector_store.similarity_search(
    query,
    k=2
)


# -----------------------------------
# STEP 10 — Display Retrieved Chunks
# -----------------------------------

print("\n========== RETRIEVED CHUNKS ==========\n")

for i, result in enumerate(results):
    print(f"Result {i+1}")
    print("-" * 40)
    print(result.page_content)
    print()