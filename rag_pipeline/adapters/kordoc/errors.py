class KordocError(RuntimeError):
    """Base error raised by the Kordoc adapter boundary."""

    def __init__(self, message: str, *, code: str = "KORDOC_ERROR") -> None:
        super().__init__(message)
        self.code = code


class KordocProcessError(KordocError):
    """Raised when the persistent Kordoc worker cannot serve a request."""


class KordocDocumentError(KordocError):
    """Raised when an uploaded document cannot be validated or normalized."""
