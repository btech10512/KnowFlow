class DocumentAlreadyExistsError:
    pass

class DocumentNotFoundError(Exception):
    pass

class DocumentAlreadyExistsError(Exception):
    """Raised when a user uploads duplicate document content."""