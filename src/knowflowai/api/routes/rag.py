
from fastapi import APIRouter
from uuid import UUID
from knowflowai.api.deps import CurrentUser, OrchestrationServiceDep, ConversationalRAGServiceDep
from knowflowai.schemas.rag import RAGRequest, RAGResponse

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@router.post("/query", response_model=RAGResponse)
def query_documents(
    request: RAGRequest,
    current_user: CurrentUser,
    orchestration_service: OrchestrationServiceDep,
):
    return orchestration_service.answer(
        request=request,
        user_id=str(current_user.id),
    )

@router.post(
    "/conversations/{conversation_id}/query",
    response_model=RAGResponse,
)
async def query_conversation(
    conversation_id: UUID,
    request: RAGRequest,
    current_user: CurrentUser,
    conversational_rag_service: ConversationalRAGServiceDep,
):
    return await conversational_rag_service.answer(
        request=request,
        user_id=current_user.id,
        conversation_id=conversation_id,
    )