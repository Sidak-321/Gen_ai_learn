from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load env
load_dotenv()

# Sample documents
documents = [
    "Python is a programming language.",
    "Machine learning helps computers learn from data.",
    "RAG combines retrieval with generation.",
    "Embeddings convert text into vectors.",
    "Vector databases store embeddings efficiently.",
    "Operating systems manage hardware and software.",
    "LangChain helps build LLM applications."
]

# Local embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector database
vector_store = Chroma.from_texts(
    texts=documents,
    embedding=embedding_model
)

# User query
query = input("Enter your search query: ")

# Similarity search
results = vector_store.similarity_search(
    query,
    k=3
)

# Print results
print("\nTop Matches:\n")

for i, doc in enumerate(results, start=1):
    print(f"{i}. {doc.page_content}")