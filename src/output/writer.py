import os
import re
from json import dumps
from typing import Any

from ..errors import FileError

_INFINITY_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|Infinity')


def to_json_text(data: Any, **kwargs: Any) -> str:
    """Serialize data to strictly valid JSON text.

    The standard json module writes infinite floats as 'Infinity',
    which is not valid JSON. Here they are written as 1e999 / -1e999:
    valid JSON numbers that parse back to +/- infinity.

    Args:
        data: Data to serialize.
        **kwargs: Extra arguments passed to json.dumps.

    Returns:
        The JSON text.

    Raises:
        TypeError: If the data cannot be serialized to JSON.
    """
    return _INFINITY_TOKEN.sub(
        lambda m: "1e999" if m.group() == "Infinity" else m.group(),
        dumps(data, **kwargs),
    )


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
    output = to_json_text(json_data, ensure_ascii=False, indent=2)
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
