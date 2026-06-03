from fastapi import APIRouter
from pydantic import BaseModel

from agent.agent import agent

router = APIRouter()

class ChatRequest(BaseModel):
    question: str

@router.post("/chat")
async def chat(req: ChatRequest):

    response = agent.run(req.question)

    return {
        "question": req.question,
        "response": response
    }