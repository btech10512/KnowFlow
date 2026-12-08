import uuid
from sqlmodel import SQLModel, Field, Relationship
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from knowflowai.models.user import User

class Conversation(SQLModel, table=True):
    id : uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    user_id : uuid.UUID = Field(foreign_key="user.id")
    title : str
    created_at : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    user: "User" = Relationship(back_populates="conversations")
    messages: list["Message"] = Relationship(back_populates="conversation")

class Message(SQLModel, table=True):
    id : uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    conversation_id : uuid.UUID = Field(foreign_key="conversation.id")
    sender : str
    content : str
    created_at : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    conversation: "Conversation" = Relationship(back_populates="messages")
