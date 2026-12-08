import uuid
from sqlmodel import SQLModel, Field, Relationship
from datetime import datetime, timezone
# from models import Document
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from knowflowai.models.document import Document
    from knowflowai.models.conversation import Conversation

class User(SQLModel, table=True):
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    full_name: str = Field(max_length=150)
    email : str = Field(unique=True, max_length=255)
    hashed_password : str
    is_active : bool = Field(default=True)
    created_at : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    documents: list["Document"] = Relationship(back_populates="user")
    conversations: list["Conversation"] = Relationship(back_populates="user")


