from json import JSONDecodeError, load
from typing import Any

from ..errors import FileError, RequestParserError
from .models import Prompt
from .utils import check_duplicates


def _transform_dict_to_model(json_data: list[dict[str, Any]]) -> list[Prompt]:
    """Convert request dictionaries into Prompt models.

    Args:
        json_data: List of dictionaries containing user prompts.

    Returns:
        List of parsed Prompt models.

    Raises:
        RequestParserError: If a request has an invalid structure
            or contains invalid prompt data.
    """

    prompts = []

    for data in json_data:
        if not isinstance(data, dict) or set(data) != {"prompt"}:
            if not data:
                raise RequestParserError("Expected 'prompt' key, got no keys.")
            raise RequestParserError(
                f"Expected only 'prompt' key, got: {set(data.keys())}."
            )
        prompt = Prompt(prompt=data["prompt"])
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
