import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.db_models import User, Resume, JobDescription, MatchResult
from app.chains.match_chain import run_match

router = APIRouter(prefix="/api", tags=["match"])


class MatchRequest(BaseModel):
    jd_text: str
    resume_id: uuid.UUID
    jd_title: str | None = None


class MatchResponse(BaseModel):
    id: uuid.UUID
    score: float
    matched_skills: list[str]
    missing_skills: list[str]
    explanation: str = ""


@router.post("/match", response_model=MatchResponse)
async def create_match(
    payload: MatchRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Resume).where(Resume.id == payload.resume_id, Resume.user_id == current_user.id)
    )
    resume = result.scalar_one_or_none()
    if not resume or resume.status != "ready":
        raise HTTPException(status_code=400, detail="Resume not found or not yet processed")

    jd = JobDescription(user_id=current_user.id, title=payload.jd_title, raw_text=payload.jd_text)
    db.add(jd)
    await db.flush()  # assigns jd.id without committing yet -- we need it for the FK below

    match_output = await run_match(payload.jd_text, str(current_user.id), str(resume.id))
    jd.extracted_skills = match_output["matched_skills"] + match_output["missing_skills"]

    match_row = MatchResult(
        user_id=current_user.id,
        resume_id=resume.id,
        jd_id=jd.id,
        score=match_output["score"],
        matched_skills=match_output["matched_skills"],
        missing_skills=match_output["missing_skills"],
    )
    db.add(match_row)
    await db.commit()
    await db.refresh(match_row)

    return MatchResponse(
        id=match_row.id,
        score=float(match_row.score),
        matched_skills=match_output["matched_skills"],
        missing_skills=match_output["missing_skills"],
        explanation=match_output["explanation"],  # only available right after generation, see note below
    )


@router.get("/match/{match_id}", response_model=MatchResponse)
async def get_match(
    match_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(MatchResult).where(MatchResult.id == match_id, MatchResult.user_id == current_user.id)
    )
    match_row = result.scalar_one_or_none()
    if not match_row:
        raise HTTPException(status_code=404, detail="Match result not found")

    return MatchResponse(
        id=match_row.id,
        score=float(match_row.score),
        matched_skills=match_row.matched_skills or [],
        missing_skills=match_row.missing_skills or [],
    )


@router.get("/match/history", response_model=list[MatchResponse])
async def match_history(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(MatchResult)
        .where(MatchResult.user_id == current_user.id)
        .order_by(MatchResult.created_at.desc())
    )
    rows = result.scalars().all()
    return [
        MatchResponse(
            id=r.id,
            score=float(r.score),
            matched_skills=r.matched_skills or [],
            missing_skills=r.missing_skills or [],
        )
        for r in rows
    ]
