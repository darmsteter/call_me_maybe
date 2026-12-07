from typing import Any


def check_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a dictionary and reject duplicate keys.

    Args:
        pairs: Key-value pairs parsed from a JSON object.

    Returns:
        Dictionary containing the parsed key-value pairs.

    Raises:
        ValueError: If a duplicate key is found.
    """
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value

    return result
