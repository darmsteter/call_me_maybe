import os
from json import dumps
from typing import Any

from ..errors import FileError


def output_json(json_data: Any, output_path: str) -> None:
    """Write data to a JSON file.

    Create the parent directory if it does not exist.

    Args:
        json_data: Data to serialize as JSON.
        output_path: Path to the output JSON file.

    Raises:
        TypeError: If the data cannot be serialized to JSON.
        FileError: If the file cannot be written.
    """
    output = dumps(json_data, ensure_ascii=False, indent=2)
    output_dir = os.path.dirname(output_path)

    try:
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write(output)
    except OSError as e:
        raise FileError(
            f"Cannot write output file '{output_path}': {e.strerror}."
        ) from e
