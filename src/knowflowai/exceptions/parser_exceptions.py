class DocumentParsingError(Exception):
    pass


class UnsupportedDocumentFormatError(DocumentParsingError):
    pass


class EmptyDocumentError(DocumentParsingError):
    pass