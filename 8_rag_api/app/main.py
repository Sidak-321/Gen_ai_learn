from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse

import shutil

from app.ingest import ingest_pdf
from app.rag import generate_response

app = FastAPI()


@app.get("/")
def home():
    return {
        "message": "RAG API Running"
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = f"data/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks = ingest_pdf(file_path)

    return {
        "message": "PDF ingested successfully",
        "chunks": chunks
    }


@app.get("/chat")
async def chat(query: str):

    return StreamingResponse(
        generate_response(query),
        media_type="text/plain"
    )