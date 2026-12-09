
import uuid

from fastapi import APIRouter, status

from knowflowai.api.deps import CurrentUser, ConversationServiceDep
from knowflowai.schemas.conversation import (
    ConversationCreate,
    ConversationRename,
    ConversationResponse,
)

router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
)


@router.post(
    "/",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    request: ConversationCreate,
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    return await conversation_service.create_conversation(
        user_id=current_user.id,
        title=request.title,
    )


@router.get(
    "/",
    response_model=list[ConversationResponse],
)
async def get_user_conversations(
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    return await conversation_service.get_user_conversations(
        user_id=current_user.id,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
async def get_conversation(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    return await conversation_service.get_conversation(
        user_id=current_user.id,
        conversation_id=conversation_id,
    )


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
async def rename_conversation(
    conversation_id: uuid.UUID,
    request: ConversationRename,
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    return await conversation_service.rename_conversation(
        user_id=current_user.id,
        conversation_id=conversation_id,
        title=request.title,
    )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_200_OK,
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    await conversation_service.delete_conversation(
        user_id=current_user.id,
        conversation_id=conversation_id,
    )

    return {"message": "Conversation deleted successfully"}


@router.get(
    "/{conversation_id}/messages",
)
async def get_conversation_messages(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    conversation_service: ConversationServiceDep,
):
    return await conversation_service.get_conversation_messages(
        user_id=current_user.id,
        conversation_id=conversation_id,
    )
