import hashlib
import uuid
from knowflowai.exceptions.document_exceptions import DocumentNotFoundError, DocumentAlreadyProcessingError
from knowflowai.models.document import Document, DocumentStatus, DocumentChunk
from knowflowai.services.document_service import DocumentService
from knowflowai.services.document_parser_service import DocumentParserService
from knowflowai.services.chunking_service import ChunkingService
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)


class DocumentIngestionService:

    def __init__(
        self,
        document_service: DocumentService,
        parser_service: DocumentParserService,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vector_store_service: VectorStoreService,
        chunk_repository: DocumentChunkRepository,
    ):
        self.document_service = document_service
        self.parser_service = parser_service
        self.chunking_service = chunking_service
        self.embedding_service = embedding_service
        self.vector_store_service = vector_store_service
        self.chunk_repository = chunk_repository

    async def _get_document(
    self,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Document:

        document = await self.document_service.get_document_by_id(
            document_id=document_id,
            user_id=user_id,
        )

        return document


    def _extract_text(self, document: Document) -> str:
        return self.parser_service.extract_text(document.file_path)

    def _create_chunks(self, text: str) -> list[str]:
        return self.chunking_service.split_text(text)

    def _generate_embeddings(
    self,
    chunks: list[str],
    ) -> list[list[float]]:
        return self.embedding_service.generate_embeddings(chunks)
    
    def _store_embeddings(
    self,
    chunks: list[str],
    embeddings: list[list[float]],
    document_id: uuid.UUID,
    user_id: uuid.UUID,
) -> list[str]:
        return self.vector_store_service.store_embeddings(
            texts=chunks,
            embeddings=embeddings,
            document_id=document_id,
            user_id=user_id,
        )

    async def _save_chunk_metadata(
    self,
    chunks: list[str],
    document_id: uuid.UUID,
) -> list[DocumentChunk]:

        chunk_records = []

        for index, chunk_text in enumerate(chunks):
            content_hash = hashlib.sha256(
                chunk_text.encode("utf-8")
            ).hexdigest()

            chunk_record = DocumentChunk(
                document_id=document_id,
                chunk_index=index,
                content_hash=content_hash,
            )

            chunk_records.append(chunk_record)

        return await self.chunk_repository.create_many(chunk_records)

    async def _mark_completed(
    self,
    document_id: uuid.UUID,
    total_chunks: int,
) -> Document:

        document = await self.document_service.document_repository.update_status(
            document_id=document_id,
            status=DocumentStatus.COMPLETED,
            total_chunks=total_chunks,
        )

        if document is None:
            raise DocumentNotFoundError()

        return document


    async def _mark_failed(self, document_id: uuid.UUID) -> Document:
        document = await self.document_service.document_repository.update_status(
            document_id=document_id,
            status=DocumentStatus.FAILED,
        )

        if document is None:
            raise DocumentNotFoundError()

        return document

    async def _mark_processing(self, document_id: uuid.UUID):
        document = await self.document_service.document_repository.claim_for_ingestion(
            document_id=document_id,
            # status=DocumentStatus.PROCESSING,
        )

        if document is None:
            raise DocumentAlreadyProcessingError()

        # await self.document_service.document_repository.session.commit()

        return document

    
    async def ingest_document(
        self,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Document:
        document = await self._get_document(document_id, user_id)

        await self._mark_processing(document_id)

        vectors_attempted = False

        try:
            # print("[INGESTION] Starting PDF/text extraction...", flush=True)
            text = self._extract_text(document)
            # print(
            #     f"[INGESTION] Extraction completed. Characters: {len(text)}",
            #     flush=True,
            # )

            # print("[INGESTION] Starting chunking...", flush=True)
            chunks = self._create_chunks(text)
            # print(
            #     f"[INGESTION] Chunking completed. Total chunks: {len(chunks)}",
            #     flush=True,
            # )
            # NEW: Stop ingestion if no chunks were produced.
            if not chunks:
                raise ValueError("Document produced no chunks")
            # print("[INGESTION] Starting embedding generation...", flush=True)
            embeddings = self._generate_embeddings(chunks)
            # print(
            #     f"[INGESTION] Embedding completed. Total embeddings: {len(embeddings)}",
            #     flush=True,
            # )
            vectors_attempted = True
            # print("[INGESTION] Starting Qdrant storage...", flush=True)
            self._store_embeddings(
                chunks=chunks,
                embeddings=embeddings,
                document_id=document_id,
                user_id=user_id,
            )
            # print("[INGESTION] Qdrant storage completed.", flush=True)
            # print("[INGESTION] Saving chunk metadata...", flush=True)
            await self._save_chunk_metadata(
                chunks=chunks,
                document_id=document_id,
            )

            document = await self._mark_completed(
                document_id=document_id,
                total_chunks=len(chunks),
            )

            await self.document_service.document_repository.session.commit()

            return document

        except Exception as ingestion_error:
            await self.document_service.document_repository.session.rollback()

            if vectors_attempted:
                try:
                    self.vector_store_service.delete_document_vectors(
                        document_id=str(document_id),
                        user_id=str(user_id),
                    )
                except Exception as cleanup_error:
                    ingestion_error.add_note(
                        f"Qdrant cleanup also failed: {cleanup_error}"
                    )

            try:
                await self._mark_failed(document_id)
                await self.document_service.document_repository.session.commit()

            except Exception as status_error:
                await self.document_service.document_repository.session.rollback()

                ingestion_error.add_note(
                    f"Could not persist FAILED status: {status_error}"
                )

            raise

    
from pathlib import Path

from pypdf import PdfReader
from docx import Document as DocxDocument

from knowflowai.exceptions.parser_exceptions import (
    DocumentParsingError,
    UnsupportedDocumentFormatError,
    EmptyDocumentError,
)



class DocumentParserService:

    def extract_text(self, file_path: str) -> str:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = path.suffix.lower()

        if extension == ".txt":
            text = self._extract_txt(path)

        elif extension == ".pdf":
            text = self._extract_pdf(path)

        elif extension == ".docx":
            text = self._extract_docx(path)

        else:
            raise UnsupportedDocumentFormatError(
                f"Unsupported document format: {extension}"
            )

        text = text.strip()

        if not text:
            raise EmptyDocumentError(
                "No extractable text found in document"
            )

        return text

    def _extract_txt(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")

        except UnicodeDecodeError as exc:
            raise DocumentParsingError(
                "Unable to decode TXT file as UTF-8"
            ) from exc

        except OSError as exc:
            raise DocumentParsingError(
                "Unable to read TXT file"
            ) from exc

    def _extract_pdf(self, path: Path) -> str:
        try:
            reader = PdfReader(str(path))

            extracted_pages = []

            for page in reader.pages:
                page_text = page.extract_text() or ""
                extracted_pages.append(page_text)

            return "\n".join(extracted_pages)

        except Exception as exc:
            raise DocumentParsingError(
                "Unable to extract text from PDF"
            ) from exc

    def _extract_docx(self, path: Path) -> str:
        try:
            document = DocxDocument(str(path))

            paragraphs = [
                paragraph.text
                for paragraph in document.paragraphs
            ]

            return "\n".join(paragraphs)

        except Exception as exc:
            raise DocumentParsingError(
                "Unable to extract text from DOCX"
            ) from exc

    

