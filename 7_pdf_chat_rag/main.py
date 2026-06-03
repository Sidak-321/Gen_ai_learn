# =========================================================
# BASIC PDF RAG (OLD VERSION)
# =========================================================

# from dotenv import load_dotenv

# # PDF Loader
# from langchain_community.document_loaders import PyPDFLoader

# # Text Splitter
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# # Embeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings

# # Vector Store
# from langchain_chroma import Chroma

# # Gemini LLM
# from langchain_google_genai import ChatGoogleGenerativeAI



# # -----------------------------------
# # STEP 1 — Load Environment Variables
# # -----------------------------------

# load_dotenv()



# # -----------------------------------
# # STEP 2 — Load PDF
# # -----------------------------------

# loader = PyPDFLoader("attention.pdf")

# documents = loader.load()

# print(f"\nLoaded {len(documents)} pages\n")



# # -----------------------------------
# # STEP 3 — Split Documents
# # -----------------------------------

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=200
# )

# docs = splitter.split_documents(documents)

# print(f"Generated {len(docs)} chunks\n")



# # -----------------------------------
# # STEP 4 — Create Embeddings
# # -----------------------------------

# embeddings = GoogleGenerativeAIEmbeddings(
#     model="gemini-embedding-001"
# )



# # -----------------------------------
# # STEP 5 — Store in Chroma
# # -----------------------------------

# vector_store = Chroma.from_documents(
#     documents=docs,
#     embedding=embeddings,
#     persist_directory="./chroma_db"
# )



# # -----------------------------------
# # STEP 6 — Create Retriever
# # -----------------------------------

# retriever = vector_store.as_retriever(
#     search_kwargs={"k": 3}
# )



# # -----------------------------------
# # STEP 7 — Load Gemini Model
# # -----------------------------------

# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash"
# )



# # -----------------------------------
# # STEP 8 — Chat Loop
# # -----------------------------------

# print("\nPDF Chatbot Ready!")
# print("Type 'exit' to quit.\n")

# while True:

#     query = input("You: ")

#     if query.lower() == "exit":
#         break


#     # -------------------------------
#     # Retrieve Relevant Chunks
#     # -------------------------------

#     relevant_docs = retriever.invoke(query)


#     # Combine context
#     context = "\n\n".join(
#         [doc.page_content for doc in relevant_docs]
#     )


#     # -------------------------------
#     # Prompt Engineering
#     # -------------------------------

#     prompt = f"""
#     Answer the question ONLY using the context below.

#     Context:
#     {context}

#     Question:
#     {query}
#     """


#     # -------------------------------
#     # Generate Answer
#     # -------------------------------

#     response = llm.invoke(prompt)


#     print("\nAI:")
#     print(response.content)
#     print()



# =========================================================
# ADVANCED PDF RAG (STABLE + PRODUCTION STYLE)
# =========================================================

import os

from dotenv import load_dotenv


# =========================================================
# PDF LOADER
# =========================================================

from langchain_community.document_loaders import (
    PyPDFLoader
)


# =========================================================
# TEXT SPLITTER
# =========================================================

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


# =========================================================
# GEMINI EMBEDDINGS + LLM
# =========================================================

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)


# =========================================================
# CHROMA VECTOR DATABASE
# =========================================================

from langchain_chroma import Chroma


# =========================================================
# PROMPT TEMPLATE
# =========================================================

from langchain_core.prompts import (
    ChatPromptTemplate
)



# =========================================================
# STEP 1 — LOAD ENV VARIABLES
# =========================================================

load_dotenv()



# =========================================================
# STEP 2 — CONFIG
# =========================================================

PDF_PATH = "attention.pdf"

CHROMA_DB_DIR = "./chroma_db"



# =========================================================
# STEP 3 — CREATE EMBEDDING MODEL
# =========================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)



# =========================================================
# STEP 4 — LOAD OR CREATE VECTOR DATABASE
# =========================================================

if os.path.exists(CHROMA_DB_DIR):

    print("\nLoading existing vector database...\n")

    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings
    )

else:

    print("\nNo existing database found.")
    print("Creating new vector database...\n")


    # -----------------------------------------------------
    # LOAD PDF
    # -----------------------------------------------------

    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    print(f"Loaded {len(documents)} pages\n")


    # -----------------------------------------------------
    # BETTER CHUNKING
    # -----------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    docs = splitter.split_documents(documents)

    print(f"Generated {len(docs)} chunks\n")


    # -----------------------------------------------------
    # CREATE CHROMA DATABASE
    # -----------------------------------------------------

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR
    )

    print("Vector database created successfully!\n")



# =========================================================
# STEP 5 — CREATE RETRIEVER
# =========================================================

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)



# =========================================================
# STEP 6 — LOAD GEMINI MODEL
# =========================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)



# =========================================================
# STEP 7 — PROMPT TEMPLATE
# =========================================================

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI PDF assistant.

Answer ONLY using the provided context.

Rules:
- If answer is not present in context,
  say:
  "I could not find the answer in the PDF."

- Keep answers concise.

- Mention page numbers if available.

Context:
{context}

Question:
{input}
""")



# =========================================================
# STEP 8 — CHAT LOOP
# =========================================================

print("======================================")
print("      ADVANCED PDF RAG READY")
print("======================================")
print("Type 'exit' to quit.\n")


while True:

    query = input("You: ")


    # -----------------------------------------------------
    # EXIT CONDITION
    # -----------------------------------------------------

    if query.lower() == "exit":

        print("\nExiting chatbot...\n")

        break


    # -----------------------------------------------------
    # RETRIEVE RELEVANT DOCUMENTS
    # -----------------------------------------------------

    relevant_docs = retriever.invoke(query)


    # -----------------------------------------------------
    # SHOW RETRIEVED CHUNKS
    # -----------------------------------------------------

    print("\n========== RETRIEVED CHUNKS ==========\n")


    for i, doc in enumerate(relevant_docs):

        print(f"Chunk {i+1}")

        print("-" * 50)

        print("Page:", doc.metadata.get("page"))

        print()

        print(doc.page_content[:400])

        print("\n")


    # -----------------------------------------------------
    # CONTEXT COMPRESSION
    # =====================================================
    # Instead of sending entire huge documents,
    # only relevant retrieved chunks are injected.
    # =====================================================

    context = "\n\n".join(
        [doc.page_content for doc in relevant_docs]
    )


    # -----------------------------------------------------
    # CREATE FINAL PROMPT
    # -----------------------------------------------------

    final_prompt = prompt.invoke({
        "context": context,
        "input": query
    })


    # -----------------------------------------------------
    # GENERATE RESPONSE
    # -----------------------------------------------------

    response = llm.invoke(final_prompt)


    # -----------------------------------------------------
    # PRINT FINAL ANSWER
    # -----------------------------------------------------

    print("========== AI RESPONSE ==========\n")

    print(response.content)

    print("\n")