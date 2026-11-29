from typing import List, Dict

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.core.config import settings

llm = ChatOpenAI(model="gpt-4o-mini", api_key=settings.OPENAI_API_KEY, temperature=0.3)


class RoadmapWeek(BaseModel):
    week: int
    topic: str
    goal: str
    resources: List[Dict[str, str]] = Field(description="Each item: {title, url, type}")


class Roadmap(BaseModel):
    weeks: List[RoadmapWeek]
    total_weeks: int
    summary: str


roadmap_parser = PydanticOutputParser(pydantic_object=Roadmap)

roadmap_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a career coach. Given a candidate's missing skills and existing "
            "skills, create a focused 3-week learning roadmap. Include specific, real, "
            "free resources (official docs, YouTube, free courses) for each week.",
        ),
        (
            "human",
            "Missing skills: {missing_skills}\nExisting skills: {existing_skills}\n\n{format_instructions}",
        ),
    ]
).partial(format_instructions=roadmap_parser.get_format_instructions())

roadmap_chain = roadmap_prompt | llm | roadmap_parser


async def generate_roadmap(missing_skills: list[str], existing_skills: list[str]) -> Roadmap:
    return await roadmap_chain.ainvoke(
        {
            "missing_skills": ", ".join(missing_skills) or "none",
            "existing_skills": ", ".join(existing_skills) or "none",
        }
    )
