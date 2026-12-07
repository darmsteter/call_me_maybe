class FunctionsParserError(Exception):
    """Raised when function definitions cannot be parsed."""


class RequestParserError(Exception):
    """Raised when user requests cannot be parsed."""


class FileError(Exception):
    """Raised when a file cannot be accessed or processed."""


class RunningError(Exception):
    """Raised when the application cannot be started correctly."""
