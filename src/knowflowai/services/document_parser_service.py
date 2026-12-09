from zipfile import BadZipFile

from pypdf.errors import PyPdfError
from docx.opc.exceptions import OpcError
from lxml.etree import XMLSyntaxError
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

        except (PyPdfError, OSError, EOFError) as exc:
            raise DocumentParsingError(
                "Unable to extract text from PDF"
            ) from exc

    def _extract_docx(self, path: Path) -> str:
        try:
            document = DocxDocument(str(path))

            paragraphs = [
                paragraph.text for paragraph in document.paragraphs
            ]

            return "\n".join(paragraphs)

        except (OpcError, BadZipFile, XMLSyntaxError, OSError) as exc:
            raise DocumentParsingError(
                "Unable to extract text from DOCX"
            ) from exc

    
