from openai import OpenAI

from app.core.config import settings

client = OpenAI(api_key=settings.OPENAI_API_KEY)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536


def embed_text(text: str) -> list[float]:
    """Returns a 1536-dim embedding vector for a single string."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embeds many chunks in ONE API call instead of one call per chunk --
    much faster and cheaper than looping embed_text() per chunk.
    """
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # OpenAI returns results in the same order as the input list.
    return [item.embedding for item in response.data]
