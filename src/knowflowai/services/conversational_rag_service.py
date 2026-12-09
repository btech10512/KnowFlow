
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from knowflowai.schemas.rag import RAGRequest, RAGResponse
from knowflowai.schemas.generation import ConversationHistoryMessage
from knowflowai.services.conversation_service import ConversationService
from knowflowai.services.orchestration_service import OrchestrationService


class ConversationalRAGService:

    def __init__(
        self,
        conversation_service: ConversationService,
        orchestration_service: OrchestrationService,
        history_limit: int,
    ):
        self.conversation_service = conversation_service
        self.orchestration_service = orchestration_service
        self.history_limit = history_limit

    async def answer(
        self,
        request: RAGRequest,
        user_id: UUID,
        conversation_id: UUID,
    ) -> RAGResponse:

        messages = await self.conversation_service.get_conversation_messages(
            user_id=user_id,
            conversation_id=conversation_id,
            limit=self.history_limit,
        )

        history = [
            ConversationHistoryMessage(
                sender=message.sender,
                content=message.content,
            )
            for message in messages
        ]

        response = await run_in_threadpool(
            self.orchestration_service.answer,
            request=request,
            user_id=str(user_id),
            conversation_history=history,
        )

        await self.conversation_service.create_message_pair(
            user_id=user_id,
            conversation_id=conversation_id,
            user_content=request.query,
            assistant_content=response.answer,
        )

        return response
