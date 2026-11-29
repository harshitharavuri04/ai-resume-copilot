from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.core.config import settings
from app.services.embedder import embed_text
from app.services import qdrant_service

llm = ChatOpenAI(model="gpt-4o-mini", api_key=settings.OPENAI_API_KEY, temperature=0)

SIMILARITY_THRESHOLD = 0.78


# ---------- Step 2: extract required skills from the JD ----------

class ExtractedSkills(BaseModel):
    skills: List[str] = Field(description="Required skills, tools, or technologies mentioned in the JD")


skill_parser = PydanticOutputParser(pydantic_object=ExtractedSkills)

skill_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract every required skill, tool, or technology mentioned in this job "
            "description. Return each as a short phrase (e.g. 'Python', 'REST APIs', 'AWS').",
        ),
        ("human", "Job description:\n{jd_text}\n\n{format_instructions}"),
    ]
).partial(format_instructions=skill_parser.get_format_instructions())

# PydanticOutputParser auto-retries malformed JSON: if the LLM's raw output
# doesn't match the ExtractedSkills schema, it sends the parse error back
# to the LLM with a "fix this" instruction before giving up.
skill_chain = skill_prompt | llm | skill_parser


# ---------- Step 7: plain-language gap explanation ----------

class GapExplanation(BaseModel):
    explanation: str = Field(description="Plain-language explanation of the match, encouraging tone")


explain_parser = PydanticOutputParser(pydantic_object=GapExplanation)

explain_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a career coach. Explain a candidate's skill match in plain, encouraging language."),
        ("human", "Matched skills: {matched}\nMissing skills: {missing}\n\n{format_instructions}"),
    ]
).partial(format_instructions=explain_parser.get_format_instructions())

explain_chain = explain_prompt | llm | explain_parser


async def run_match(jd_text: str, user_id: str, resume_id: str) -> dict:
    """Runs the full 8-step JD matching flow from the design doc (steps 1 & 8 happen in the route)."""

    # Step 2
    extracted = await skill_chain.ainvoke({"jd_text": jd_text})
    jd_skills = extracted.skills

    matched_skills: list[str] = []
    missing_skills: list[str] = []

    # Steps 3-5: embed each JD skill, search THIS user's resume chunks, threshold match
    for skill in jd_skills:
        vector = embed_text(skill)
        results = qdrant_service.search_chunks(user_id=user_id, query_vector=vector, resume_id=resume_id, top_k=3)
        max_similarity = max((point.score for point in results), default=0.0)
        if max_similarity > SIMILARITY_THRESHOLD:
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    # Step 6
    total = len(jd_skills)
    score = round((len(matched_skills) / total) * 100, 2) if total else 0.0

    # Step 7
    explanation_result = await explain_chain.ainvoke(
        {
            "matched": ", ".join(matched_skills) or "none",
            "missing": ", ".join(missing_skills) or "none",
        }
    )

    return {
        "score": score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "explanation": explanation_result.explanation,
    }
