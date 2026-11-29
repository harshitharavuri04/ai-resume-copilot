from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from app.core.config import settings
from app.services.embedder import embed_text
from app.services import qdrant_service

# streaming=True is required for .astream() to yield token-by-token
# instead of waiting for the full response and returning it in one chunk.
llm = ChatOpenAI(model="gpt-4o-mini", api_key=settings.OPENAI_API_KEY, temperature=0.2, streaming=True)

SYSTEM_PROMPT = (
    "You are a career coach. Answer ONLY from the resume context below. "
    "Do not invent, assume, or add skills or experience not explicitly mentioned. "
    "If the answer isn't in the context, say you don't see that in the resume."
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("system", "Context:\n{context}"),
        ("human", "{question}"),
    ]
)


def _retrieve(inputs: dict) -> list:
    """
    inputs: {"question": str, "user_id": str, "resume_id": str | None}
    Embeds the question, then reuses the SAME search_chunks() function
    from Week 1 -- the user_id filter is enforced there, so every chain
    that calls this automatically inherits that safety guarantee.
    """
    query_vector = embed_text(inputs["question"])
    return qdrant_service.search_chunks(
        user_id=inputs["user_id"],
        query_vector=query_vector,
        resume_id=inputs.get("resume_id"),
        top_k=5,
    )


def _format_docs(chunks: list) -> str:
    return "\n\n".join(point.payload["chunk_text"] for point in chunks)


retriever = RunnableLambda(_retrieve) | RunnableLambda(_format_docs)

# LCEL "dict step": each key runs in parallel against the SAME input dict.
# retriever gets the full {"question", "user_id", "resume_id"} dict;
# the question branch just plucks out the question string.
chain = (
    {
        "context": retriever,
        "question": RunnableLambda(lambda x: x["question"]),
    }
    | prompt
    | llm
    | StrOutputParser()
)


async def ask_resume_question(question: str, user_id: str, resume_id: str | None = None) -> str:
    """Non-streaming version -- returns the full answer at once."""
    return await chain.ainvoke({"question": question, "user_id": user_id, "resume_id": resume_id})


async def stream_resume_answer(question: str, user_id: str, resume_id: str | None = None):
    """Streaming version -- yields answer tokens as they arrive from the LLM."""
    async for token in chain.astream({"question": question, "user_id": user_id, "resume_id": resume_id}):
        yield token
