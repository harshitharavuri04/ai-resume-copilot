from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.security import get_current_user
from app.models.db_models import User
from app.chains.resume_chain import stream_resume_answer

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    question: str
    resume_id: str | None = None


@router.post("/chat")
async def chat(payload: ChatRequest, current_user: User = Depends(get_current_user)):
    async def event_generator():
        async for token in stream_resume_answer(payload.question, str(current_user.id), payload.resume_id):
            # SSE format: each message is "data: <text>\n\n" -- the DOUBLE
            # newline is what tells the browser's EventSource "message boundary here."
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
