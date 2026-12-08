
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from knowflowai.db.database import get_session
from knowflowai.repositories.user_repository import UserRepository
from knowflowai.services.user_service import UserService


# Database session dependency
SessionDep = Annotated[AsyncSession, Depends(get_session)]


# User repository dependency
def get_user_repository(
    session: SessionDep
) -> UserRepository:
    return UserRepository(session)


# User service dependency
def get_user_service(
    user_repository: Annotated[
        UserRepository,
        Depends(get_user_repository)
    ]
) -> UserService:
    return UserService(user_repository)
