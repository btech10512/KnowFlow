class FileValidationError(Exception):
    """Raised when an uploaded file fails validation."""


class FileStorageError(Exception):
    """Raised when an uploaded file cannot be stored."""