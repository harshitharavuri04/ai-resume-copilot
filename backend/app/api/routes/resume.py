import json
import uuid

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, BackgroundTasks
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from openai import OpenAI

from app.core.database import get_db, AsyncSessionLocal
from app.core.security import get_current_user
from app.core.config import settings
from app.models.db_models import User, Resume
from app.models.schemas import ResumeUploadResponse, ResumeStatusResponse, ResumeOut
from app.services.pdf_parser import extract_text
from app.services import qdrant_service

router = APIRouter(prefix="/api/resume", tags=["resume"])

llm_client = OpenAI(api_key=settings.OPENAI_API_KEY)

SECTION_PARSE_PROMPT = """You are a resume parser. Classify the following resume text
into these four categories: skills, experience, education, projects.

Return ONLY valid JSON (no markdown backticks, no commentary) in this exact shape:
{{"skills": [...], "experience": [...], "education": [...], "projects": [...]}}

Resume text:
{resume_text}
"""


def parse_sections_with_llm(raw_text: str) -> dict:
    """
    Single LLM call that classifies resume text into sections.
    NOTE: this is a plain call for Day 5. In Week 2 this gets promoted
    into a proper LangChain chain with a PydanticOutputParser + retry.
    """
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": SECTION_PARSE_PROMPT.format(resume_text=raw_text[:12000])}],
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        # Never let a malformed LLM response crash ingestion.
        return {"skills": [], "experience": [], "education": [], "projects": []}


async def process_resume_background(resume_id: str, user_id: str, file_bytes: bytes, filename: str):
    """
    Runs AFTER the upload response has already been sent to the client.
    Owns its own DB session because the request's session is closed by
    the time this executes.
    """
    async with AsyncSessionLocal() as db:
        try:
            # Step 2-3: extract + clean text
            raw_text = extract_text(file_bytes)

            # Step 4: classify into sections via LLM
            parsed_sections = parse_sections_with_llm(raw_text)

            # Step 5: save raw text + parsed sections to Postgres
            result = await db.execute(select(Resume).where(Resume.id == resume_id))
            resume = result.scalar_one()
            resume.raw_text = raw_text
            resume.parsed_sections = parsed_sections
            await db.commit()

            # Step 6-8: chunk, embed, and upsert to Qdrant
            qdrant_service.ensure_collection()
            qdrant_service.delete_by_resume_id(user_id, resume_id)  # safe: replacement chunks follow immediately
            points = qdrant_service.chunk_and_embed(user_id, resume_id, raw_text)
            qdrant_service.upsert_chunks(points)

            resume.status = "ready"
            await db.commit()

        except Exception as e:
            # Never fail silently -- mark the row as errored so polling stops cleanly.
            result = await db.execute(select(Resume).where(Resume.id == resume_id))
            resume = result.scalar_one_or_none()
            if resume:
                resume.status = "error"
                await db.commit()
            print(f"[resume ingestion error] resume_id={resume_id}: {e}")


@router.post("/upload", response_model=ResumeUploadResponse)
async def upload_resume(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported right now")

    file_bytes = await file.read()
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 10MB limit")

    resume = Resume(
        id=uuid.uuid4(),
        user_id=current_user.id,
        filename=file.filename,
        status="processing",
    )
    db.add(resume)
    await db.commit()
    await db.refresh(resume)

    # Returns immediately -- ingestion happens after the response is sent.
    background_tasks.add_task(
        process_resume_background, str(resume.id), str(current_user.id), file_bytes, file.filename
    )

    return ResumeUploadResponse(resume_id=resume.id, status=resume.status)


@router.get("/{resume_id}/status", response_model=ResumeStatusResponse)
async def get_resume_status(
    resume_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Resume).where(Resume.id == resume_id, Resume.user_id == current_user.id)
    )
    resume = result.scalar_one_or_none()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    return ResumeStatusResponse(status=resume.status)


@router.get("/{resume_id}", response_model=ResumeOut)
async def get_resume(
    resume_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Resume).where(Resume.id == resume_id, Resume.user_id == current_user.id)
    )
    resume = result.scalar_one_or_none()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    return resume


@router.delete("/{resume_id}")
async def delete_resume(
    resume_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Resume).where(Resume.id == resume_id, Resume.user_id == current_user.id)
    )
    resume = result.scalar_one_or_none()
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")

    qdrant_service.delete_by_resume_id(str(current_user.id), str(resume_id))
    await db.delete(resume)
    await db.commit()
    return {"deleted": True}
