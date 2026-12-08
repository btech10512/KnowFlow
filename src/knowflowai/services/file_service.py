import hashlib
import uuid

from pathlib import Path
from fastapi import UploadFile

from knowflowai.exceptions.file_exceptions import (
    FileValidationError,
    FileStorageError,
)


class FileService:

    ALLOWED_EXTENSIONS = {
        ".pdf",
        ".txt",
        ".docx",
    }

    MAX_FILE_SIZE = 100 * 1024 * 1024  # 10 MB

    CHUNK_SIZE = 1024 * 1024  # 1 MB

    def __init__(self):
        self.upload_directory = (
            Path(__file__).resolve().parents[3]
            / "data"
            / "uploads"
        )

    def validate_file(self, file: UploadFile) -> None:
        if not file.filename:
            raise FileValidationError("Filename is required.")

        extension = Path(file.filename).suffix.lower()

        if extension not in self.ALLOWED_EXTENSIONS:
            raise FileValidationError("Unsupported file type.")

    async def save_file(self, file: UploadFile) -> tuple[str, str]:
        self.validate_file(file)

        self.upload_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        extension = Path(file.filename).suffix.lower()

        # Generate a unique name instead of trusting the user's filename
        stored_filename = f"{uuid.uuid4()}{extension}"

        destination = self.upload_directory / stored_filename
        temporary_path = destination.with_suffix(
            destination.suffix + ".part"
        )

        file_hash = hashlib.sha256()
        total_size = 0

        try:
            with temporary_path.open("wb") as output_file:

                while chunk := await file.read(self.CHUNK_SIZE):

                    total_size += len(chunk)

                    if total_size > self.MAX_FILE_SIZE:
                        raise FileValidationError(
                            "File size exceeds the 10 MB limit."
                        )

                    file_hash.update(chunk)
                    output_file.write(chunk)

            temporary_path.replace(destination)

            return str(destination), file_hash.hexdigest()

        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)

            if isinstance(exc, FileValidationError):
                raise

            raise FileStorageError(
                "Failed to store the uploaded file."
            ) from exc

        finally:
            await file.close()
    
    def delete_file(self, file_path: str) -> None:
        path = Path(file_path)
        path.unlink(missing_ok=True)