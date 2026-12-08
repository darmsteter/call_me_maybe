from json import JSONDecodeError, load
from typing import Any

from pydantic import ValidationError

from ..errors import FileError, RequestParserError, format_validation_error
from .models import Prompt
from .utils import check_duplicates


def _transform_dict_to_model(json_data: list[dict[str, Any]]) -> list[Prompt]:
    """Convert request dictionaries into Prompt models.

    Args:
        json_data: List of dictionaries containing user prompts.

    Returns:
        List of parsed Prompt models.

    Raises:
        RequestParserError: If the data is not a non-empty list,
            a request has an invalid structure
            or contains invalid prompt data.
    """
    if not isinstance(json_data, list):
        raise RequestParserError(
            "Expected a JSON array of requests, "
            f"got {type(json_data).__name__}."
        )
    if not json_data:
        raise RequestParserError("No requests found: the list is empty.")

    prompts = []

    for data in json_data:
        if not isinstance(data, dict):
            raise RequestParserError(
                f"Expected a request object, got {type(data).__name__}: "
                f"{data!r}."
            )
        if set(data) != {"prompt"}:
            if not data:
                raise RequestParserError("Expected 'prompt' key, got no keys.")
            raise RequestParserError(
                f"Expected only 'prompt' key, got: {set(data.keys())}."
            )
        try:
            prompt = Prompt(prompt=data["prompt"])
        except ValidationError as e:
            raise RequestParserError(format_validation_error(e)) from e
        prompts.append(prompt)
    return prompts


def read_requests_file(file_path: str) -> list[Prompt]:
    """Read and parse user requests from a JSON file.

    Args:
        file_path: Path to the JSON file.

    Returns:
        List of parsed Prompt models.

    Raises:
        FileError: If the file cannot be accessed.
        RequestParserError: If the JSON or request data is invalid.
    """
    try:
        with open(file_path) as f:
            jsons = load(f, object_pairs_hook=check_duplicates)
        prompts = _transform_dict_to_model(jsons)
        return prompts
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        raise FileError(str(e))
    except JSONDecodeError as e:
        raise RequestParserError(f"Incorrect JSON format: {e}")
    except ValueError as e:
        raise RequestParserError(f"Duplicate key in JSON: {e}")
    except KeyError as e:
        raise RequestParserError(str(e))
