
# from typing import Annotated

# from fastapi import Depends
# from sqlalchemy.ext.asyncio import AsyncSession

# from knowflowai.db.database import get_session
# from knowflowai.repositories.user_repository import UserRepository
# from knowflowai.services.user_service import UserService


# # Database session dependency
# SessionDep = Annotated[AsyncSession, Depends(get_session)]


# # User repository dependency
# def get_user_repository(
#     session: SessionDep
# ) -> UserRepository:
#     return UserRepository(session)


# # User service dependency
# def get_user_service(
#     user_repository: Annotated[
#         UserRepository,
#         Depends(get_user_repository)
#     ]
# ) -> UserService:
#     return UserService(user_repository)

import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from knowflowai.db.database import get_session
from knowflowai.models.user import User
from knowflowai.repositories.user_repository import UserRepository
from knowflowai.services.user_service import UserService
from knowflowai.services.token_service import decode_access_token
from knowflowai.exceptions.user_exceptions import InvalidCredentialsError


# Database session dependency
SessionDep = Annotated[AsyncSession, Depends(get_session)]
# JWT bearer token dependency
# oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

bearer_scheme = HTTPBearer()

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


# Current authenticated user dependency
async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials,
        Depends(bearer_scheme)
    ],
    session: SessionDep
) -> User:

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        token = credentials.credentials

        payload = decode_access_token(token)

        user_id = payload.get("sub")

        if not user_id:
            raise credentials_exception

        user_uuid = uuid.UUID(user_id)

    except (InvalidCredentialsError, ValueError, TypeError):
        raise credentials_exception

    user_repository = UserRepository(session)

    user = await user_repository.get_by_id(user_uuid)

    if user is None:
        raise credentials_exception

    return user
CurrentUser = Annotated[User, Depends(get_current_user)]