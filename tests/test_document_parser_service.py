
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from knowflowai.services.document_parser_service import (
    DocumentParserService,
)
from knowflowai.exceptions.parser_exceptions import (
    DocumentParsingError,
    UnsupportedDocumentFormatError,
    EmptyDocumentError,
)


@pytest.fixture
def parser():
    return DocumentParserService()


def test_extract_text_from_txt_success(parser, tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello KnowFlowAI", encoding="utf-8")

    result = parser.extract_text(str(file_path))

    assert result == "Hello KnowFlowAI"


def test_extract_text_from_pdf_success(parser, tmp_path):
    file_path = tmp_path / "sample.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)

    with open(file_path, "wb") as file:
        writer.write(file)

    # A blank PDF has no extractable text.
    with pytest.raises(EmptyDocumentError):
        parser.extract_text(str(file_path))


def test_extract_text_from_docx_success(parser, tmp_path):
    file_path = tmp_path / "sample.docx"

    document = DocxDocument()
    document.add_paragraph("Hello KnowFlowAI")
    document.save(file_path)

    result = parser.extract_text(str(file_path))

    assert result == "Hello KnowFlowAI"


def test_unsupported_document_format(parser, tmp_path):
    file_path = tmp_path / "sample.xlsx"
    file_path.write_text("Some content", encoding="utf-8")

    with pytest.raises(UnsupportedDocumentFormatError):
        parser.extract_text(str(file_path))


def test_empty_txt_file(parser, tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        parser.extract_text(str(file_path))


def test_file_not_found(parser, tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        parser.extract_text(str(file_path))


def test_invalid_pdf(parser, tmp_path):
    file_path = tmp_path / "invalid.pdf"
    file_path.write_text("This is not a valid PDF", encoding="utf-8")

    with pytest.raises(DocumentParsingError):
        parser.extract_text(str(file_path))


def test_invalid_utf8_txt_file(parser, tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(DocumentParsingError):
        parser.extract_text(str(file_path))


def test_corrupted_docx_file(parser, tmp_path):
    file_path = tmp_path / "corrupted.docx"
    file_path.write_bytes(b"This is not a valid DOCX file")

    with pytest.raises(DocumentParsingError):
        parser.extract_text(str(file_path))


def test_empty_docx_file(parser, tmp_path):
    file_path = tmp_path / "empty.docx"

    document = DocxDocument()
    document.save(file_path)

    with pytest.raises(EmptyDocumentError):
        parser.extract_text(str(file_path))
