from pydantic import BaseModel
from sqlmodel import SQLModel
import uuid
from pydantic import EmailStr
class UserCreate(SQLModel):
    full_name: str
    email: EmailStr
    password: str

class UserResponse(SQLModel):
    id: uuid.UUID
    full_name: str
    email: EmailStr
    is_active: bool

    model_config = {"from_attributes": True}

class UserUpdate(SQLModel):
    full_name: str | None = None
    email: EmailStr | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserLogin(BaseModel):
    email: EmailStr
    password: str