import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.db_models import User, Resume
from app.chains.interview_chain import (
    generate_questions,
    evaluate_answer,
    InterviewQuestions,
    InterviewEvaluation,
)

router = APIRouter(prefix="/api/interview", tags=["interview"])


class GenerateRequest(BaseModel):
    jd_text: str
    resume_id: uuid.UUID


@router.post("/generate", response_model=InterviewQuestions)
async def generate(
    payload: GenerateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Resume).where(Resume.id == payload.resume_id, Resume.user_id == current_user.id)
    )
    resume = result.scalar_one_or_none()
    if not resume or resume.status != "ready":
        raise HTTPException(status_code=400, detail="Resume not found or not yet processed")

    return await generate_questions(payload.jd_text, resume.parsed_sections or {})


class EvaluateRequest(BaseModel):
    question: str
    answer: str
    jd_context: str = ""


@router.post("/evaluate", response_model=InterviewEvaluation)
async def evaluate(payload: EvaluateRequest, current_user: User = Depends(get_current_user)):
    return await evaluate_answer(payload.question, payload.answer, payload.jd_context)


# NOTE: WS /api/interview/session and GET /api/interview/{id}/summary are
# Week 3 / Day 18 work -- they need a live WebSocket loop AND a new
# `interview_sessions` table that isn't in the current Postgres schema yet
# (see the takeaways message for details). Generate + evaluate above are
# the full Day 11-12 deliverable: test them directly via Postman/curl for now.
