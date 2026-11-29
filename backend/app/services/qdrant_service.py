import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.services.embedder import embed_batch

COLLECTION_NAME = "resume_chunks"
VECTOR_SIZE = 1536

client = QdrantClient(url=settings.QDRANT_URL)


def ensure_collection():
    """
    Creates the resume_chunks collection if it doesn't already exist.
    Safe to call on every app startup.
    """
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def delete_by_resume_id(user_id: str, resume_id: str):
    """
    Deletes all existing chunks for this resume before re-ingesting.
    IMPORTANT (per design doc Decision 2): only call this right before
    inserting the replacement chunks -- never delete without a follow-up
    insert, or a failed re-upload leaves the user with no searchable data.
    """
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                FieldCondition(key="resume_id", match=MatchValue(value=resume_id)),
            ]
        ),
    )


def chunk_and_embed(user_id: str, resume_id: str, raw_text: str, section_type: str = "full_resume"):
    """
    Splits raw_text into overlapping chunks, embeds each one, and returns
    a list of Qdrant PointStructs ready to upsert.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(raw_text)

    if not chunks:
        return []

    vectors = embed_batch(chunks)

    points = []
    for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "user_id": user_id,
                    "resume_id": resume_id,
                    "section_type": section_type,
                    "chunk_text": chunk_text,
                    "chunk_index": idx,
                },
            )
        )
    return points


def upsert_chunks(points: list[PointStruct]):
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)


def search_chunks(user_id: str, query_vector: list[float], resume_id: str | None = None, top_k: int = 5):
    """
    CRITICAL (Design Decision 1): every search MUST filter by user_id,
    or User A's resume chunks can leak into User B's results.
    """
    must_conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    if resume_id:
        must_conditions.append(FieldCondition(key="resume_id", match=MatchValue(value=resume_id)))

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=Filter(must=must_conditions),
        limit=top_k,
    )
    return results.points
