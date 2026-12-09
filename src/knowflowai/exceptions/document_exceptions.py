class DocumentNotFoundError(Exception):
    pass


class DocumentAlreadyExistsError(Exception):
    """Raised when a user uploads duplicate document content."""


class DocumentAlreadyProcessingError(Exception):
    """Raised when a document cannot be claimed for ingestion."""