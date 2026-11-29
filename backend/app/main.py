from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import engine, Base
from app.api.routes import auth, resume
from app.services.qdrant_service import ensure_collection

# Import models so Base.metadata knows about every table before create_all runs.
from app.models import db_models  # noqa: F401


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create Postgres tables + Qdrant collection if they don't exist yet.
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    ensure_collection()
    yield
    # (Shutdown logic would go here if we needed it.)


app = FastAPI(title="AI Resume & Interview Copilot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server, added in Week 3
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(resume.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
