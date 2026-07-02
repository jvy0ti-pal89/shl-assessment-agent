from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


class Role(str, Enum):
    system = 'system'
    user = 'user'
    assistant = 'assistant'


class Message(BaseModel):
    role: Role
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


class AssessmentMetadata(BaseModel):
    name: str
    url: HttpUrl
    test_type: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[AssessmentMetadata] = Field(default_factory=list)
    end_of_conversation: bool = False
