from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

# The async engine manages the connection pool to Postgres.
# echo=False keeps SQL logging off; flip to True while debugging queries.
engine = create_async_engine(settings.DATABASE_URL, echo=False, future=True)

# async_sessionmaker builds new AsyncSession objects on demand.
# expire_on_commit=False lets us keep using objects after commit
# without SQLAlchemy re-fetching them from the DB.
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


class Base(DeclarativeBase):
    """All ORM models inherit from this."""
    pass


async def get_db():
    """
    FastAPI dependency — yields a DB session per request and
    guarantees it's closed afterwards, even if the request errors out.
    """
    async with AsyncSessionLocal() as session:
        yield session
