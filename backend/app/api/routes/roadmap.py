import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.db_models import User, MatchResult, Roadmap as RoadmapModel
from app.chains.roadmap_chain import generate_roadmap

router = APIRouter(prefix="/api/roadmap", tags=["roadmap"])


@router.post("/generate/{match_id}")
async def create_roadmap(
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

    existing_skills = match_row.matched_skills or []
    missing_skills = match_row.missing_skills or []

    roadmap_output = await generate_roadmap(missing_skills, existing_skills)

    roadmap_row = RoadmapModel(
        user_id=current_user.id,
        match_result_id=match_row.id,
        weeks=[w.model_dump() for w in roadmap_output.weeks],
    )
    db.add(roadmap_row)
    await db.commit()
    await db.refresh(roadmap_row)

    return {
        "id": roadmap_row.id,
        "weeks": roadmap_output.weeks,
        "total_weeks": roadmap_output.total_weeks,
        "summary": roadmap_output.summary,
    }


@router.get("/{match_id}")
async def get_roadmap(
    match_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(RoadmapModel).where(
            RoadmapModel.match_result_id == match_id, RoadmapModel.user_id == current_user.id
        )
    )
    roadmap_row = result.scalar_one_or_none()
    if not roadmap_row:
        raise HTTPException(status_code=404, detail="Roadmap not found")
    return {"id": roadmap_row.id, "weeks": roadmap_row.weeks}
