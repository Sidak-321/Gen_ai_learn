from google import genai

from app.config import GEMINI_API_KEY
from app.db import collection, embedding_model

client = genai.Client(api_key=GEMINI_API_KEY)


def retrieve_chunks(query, k=3):

    query_embedding = embedding_model.encode(query)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k
    )

    documents = results.get("documents", [])

    if not documents or not documents[0]:
        return ["No documents found"]

    return documents[0]


def generate_response(query):

    try:

        chunks = retrieve_chunks(query)

        context = "\n\n".join(chunks)

        prompt = f"""
        Answer the question using the context below.

        Context:
        {context}

        Question:
        {query}
        """

        response = client.models.generate_content_stream(
            model="gemini-2.0-flash",
            contents=prompt
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text

    except Exception as e:
        yield f"Error: {str(e)}"