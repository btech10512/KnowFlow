from typing import Literal

from pydantic import BaseModel, Field


class ConversationHistoryMessage(BaseModel):
    sender: Literal["user", "assistant"]
    content: str


class GenerationRequest(BaseModel):
    query: str = Field(min_length=1)
    context: str
    conversation_history: list[ConversationHistoryMessage] = Field(
        default_factory=list
    )


class GenerationResponse(BaseModel):
    query: str
    answer: str