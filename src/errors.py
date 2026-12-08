from pydantic import ValidationError


class FunctionsParserError(Exception):
    """Raised when function definitions cannot be parsed."""


class RequestParserError(Exception):
    """Raised when user requests cannot be parsed."""


class FileError(Exception):
    """Raised when a file cannot be accessed or processed."""


class RunningError(Exception):
    """Raised when the application cannot be started correctly."""


class ModelError(Exception):
    """Raised when the language model cannot be loaded."""


def format_validation_error(e: ValidationError) -> str:
    """Format Pydantic validation errors into readable messages.

    Args:
        e: Pydantic validation error containing one or more errors.

    Returns:
        A string containing formatted error messages, separated by newlines.
    """
    messages = []

    for error in e.errors():
        field = error["loc"][-1] if error["loc"] else "unknown field"
        value = error.get("input")
        error_type = error["type"]
        context = error.get("ctx", {})

        if error_type == "value_error":
            messages.append(str(context.get("error", error["msg"])))
        elif error_type == "missing":
            messages.append(f"Missing required field '{field}'.")
        elif error_type == "string_type":
            messages.append(
                f"Invalid value '{value}' for '{field}'. "
                "Expected a string."
            )
        elif error_type == "string_too_short":
            messages.append(
                f"Invalid value '{value}' for '{field}'. "
                f"Expected at least {context['min_length']} character(s)."
            )
        elif error_type == "string_too_long":
            messages.append(
                f"Value for '{field}' is too long. "
                f"Expected at most {context['max_length']} characters."
            )
        elif error_type == "enum":
            messages.append(
                f"Invalid value '{value}' for '{field}'. "
                f"Expected one of: {context['expected']}."
            )
        else:
            messages.append(
                f"Invalid value '{value}' for '{field}': {error['msg']}."
            )
    return "\n".join(messages)
