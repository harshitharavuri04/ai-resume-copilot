import uuid
from datetime import datetime
from typing import Optional, Any

from pydantic import BaseModel, EmailStr, ConfigDict


# ---------- Auth ----------

class UserCreate(BaseModel):
    email: EmailStr
    password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: uuid.UUID
    email: EmailStr
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ---------- Resume ----------

class ResumeUploadResponse(BaseModel):
    resume_id: uuid.UUID
    status: str


class ResumeStatusResponse(BaseModel):
    status: str


class ResumeOut(BaseModel):
    id: uuid.UUID
    filename: Optional[str]
    parsed_sections: Optional[dict[str, Any]]
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
