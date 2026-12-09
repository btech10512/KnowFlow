from pydantic import BaseModel, Field


class GenerationRequest(BaseModel):
    query: str = Field(min_length=1)
    context: str


class GenerationResponse(BaseModel):
    query: str
    answer: str