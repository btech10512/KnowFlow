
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
from knowflowai.repositories.conversation_repository import ConversationRepository
from knowflowai.repositories.message_repository import MessageRepository
from knowflowai.services.conversation_service import ConversationService
from knowflowai.services.conversational_rag_service import (
    ConversationalRAGService,
)
from fastapi import Request

from knowflowai.services.orchestration_service import OrchestrationService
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
from knowflowai.core.config import settings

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

def get_orchestration_service(
    request: Request,
) -> OrchestrationService:
    return request.app.state.orchestration_service


OrchestrationServiceDep = Annotated[
    OrchestrationService,
    Depends(get_orchestration_service),
]

def get_conversation_service(
    session: SessionDep,
) -> ConversationService:

    return ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )


ConversationServiceDep = Annotated[
    ConversationService,
    Depends(get_conversation_service),
]

def get_conversational_rag_service(
    conversation_service: ConversationServiceDep,
    orchestration_service: OrchestrationServiceDep,
) -> ConversationalRAGService:
    return ConversationalRAGService(
        conversation_service=conversation_service,
        orchestration_service=orchestration_service,
        history_limit=settings.conversation_history_max_messages,
    )


ConversationalRAGServiceDep = Annotated[
    ConversationalRAGService,
    Depends(get_conversational_rag_service),
]