from typing import List

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.core.config import settings

# Design Decision 5: gpt-4o-mini for generation (cheap, good enough),
# gpt-4o for evaluation (reasoning quality matters more when judging answers).
generator_llm = ChatOpenAI(model="gpt-4o-mini", api_key=settings.OPENAI_API_KEY, temperature=0.4)
evaluator_llm = ChatOpenAI(model="gpt-4o", api_key=settings.OPENAI_API_KEY, temperature=0)


# ---------- Day 11: question generation ----------

class InterviewQuestion(BaseModel):
    question: str
    difficulty: str = Field(description="easy | medium | hard")
    topic: str


class InterviewQuestions(BaseModel):
    questions: List[InterviewQuestion]


question_parser = PydanticOutputParser(pydantic_object=InterviewQuestions)

question_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a technical interviewer. Generate 8 interview questions mixing "
            "conceptual, practical, and project-based questions, tailored to the job "
            "description and the candidate's resume.",
        ),
        (
            "human",
            "Job description:\n{jd_text}\n\nCandidate resume sections:\n{resume_sections}\n\n{format_instructions}",
        ),
    ]
).partial(format_instructions=question_parser.get_format_instructions())

question_chain = question_prompt | generator_llm | question_parser


async def generate_questions(jd_text: str, resume_sections: dict) -> InterviewQuestions:
    return await question_chain.ainvoke({"jd_text": jd_text, "resume_sections": resume_sections})


# ---------- Day 12: answer evaluation ----------

class InterviewEvaluation(BaseModel):
    score: float = Field(description="0.0 to 10.0")
    strengths: List[str]
    weaknesses: List[str]
    ideal_answer_hint: str


eval_parser = PydanticOutputParser(pydantic_object=InterviewEvaluation)

eval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict but fair technical interviewer. Evaluate this answer for "
            "technical accuracy, completeness, and clarity. Be specific in your feedback.",
        ),
        (
            "human",
            "Question: {question}\nCandidate's answer: {answer}\nJob context: {jd_context}\n\n{format_instructions}",
        ),
    ]
).partial(format_instructions=eval_parser.get_format_instructions())

eval_chain = eval_prompt | evaluator_llm | eval_parser


async def evaluate_answer(question: str, answer: str, jd_context: str = "") -> InterviewEvaluation:
    return await eval_chain.ainvoke({"question": question, "answer": answer, "jd_context": jd_context})
