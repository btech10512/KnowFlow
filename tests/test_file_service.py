import hashlib
from io import BytesIO

import pytest
from fastapi import UploadFile

from knowflowai.services.file_service import FileService
from knowflowai.exceptions.file_exceptions import FileValidationError


@pytest.fixture
def file_service(tmp_path):
    service = FileService()
    service.upload_directory = tmp_path
    return service


@pytest.mark.asyncio
async def test_save_file_success(file_service):
    content = b"This is a test document."

    file = UploadFile(
        filename="test.txt",
        file=BytesIO(content)
    )

    file_path, file_hash = await file_service.save_file(file)

    assert file_path is not None
    assert file_hash == hashlib.sha256(content).hexdigest()
    assert file_service.upload_directory.joinpath(
        file_path.split("/")[-1]
    ).exists()


@pytest.mark.asyncio
async def test_save_file_unsupported_extension(file_service):
    file = UploadFile(
        filename="malware.exe",
        file=BytesIO(b"test content")
    )

    with pytest.raises(FileValidationError):
        await file_service.save_file(file)


@pytest.mark.asyncio
async def test_save_file_exceeds_size_limit(file_service):
    content = b"a" * (100 * 1024 * 1024 + 1)

    file = UploadFile(
        filename="large.txt",
        file=BytesIO(content)
    )

    with pytest.raises(FileValidationError):
        await file_service.save_file(file)

    assert list(file_service.upload_directory.iterdir()) == []


@pytest.mark.asyncio
async def test_save_file_generates_unique_filenames(file_service):
    file1 = UploadFile(
        filename="document.txt",
        file=BytesIO(b"first document")
    )

    file2 = UploadFile(
        filename="document.txt",
        file=BytesIO(b"second document")
    )

    path1, _ = await file_service.save_file(file1)
    path2, _ = await file_service.save_file(file2)

    assert path1 != path2


@pytest.mark.asyncio
async def test_save_file_preserves_content(file_service):
    content = b"KnowFlowAI file storage test."

    file = UploadFile(
        filename="content.txt",
        file=BytesIO(content)
    )

    file_path, _ = await file_service.save_file(file)

    with open(file_path, "rb") as saved_file:
        assert saved_file.read() == content