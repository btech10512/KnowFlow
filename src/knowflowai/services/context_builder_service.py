
from knowflowai.schemas.retrieval import RetrievalResponse
from knowflowai.schemas.context import (
    ContextResponse,
    ContextSource,
)


class ContextBuilderService:

    def __init__(self, max_context_chars: int = 12000):
        if max_context_chars <= 0:
            raise ValueError("Maximum context size must be greater than zero")

        self.max_context_chars = max_context_chars

    def build_context(
        self,
        retrieval: RetrievalResponse,
    ) -> ContextResponse:
        """Build LLM-ready context from retrieved document chunks."""

        context_parts = []
        sources = []
        current_size = 0

        for chunk in retrieval.results:
            separator = "\n\n" if context_parts else ""
            required_size = len(separator) + len(chunk.text)

            if current_size + required_size > self.max_context_chars:
                break

            context_parts.append(chunk.text)
            current_size += required_size

            sources.append(
                ContextSource(
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    score=chunk.score,
                )
            )

        context = "\n\n".join(context_parts)

        return ContextResponse(
            query=retrieval.query,
            context=context,
            sources=sources,
            total_sources=len(sources),
        )
