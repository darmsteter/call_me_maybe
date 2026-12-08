from json import JSONDecodeError, load
from typing import Any

from pydantic import ValidationError

from ..enums import Fields
from ..errors import FileError, FunctionsParserError, format_validation_error
from .models import Function, Parameter
from .utils import check_duplicates


def _parse_function(data: dict[str, Any]) -> Function:
    """Parse a function definition into a Function model.

    Args:
        data: Dictionary containing the function definition.

    Returns:
        Parsed function model.

    Raises:
        FunctionsParserError: If the function definition is invalid.
    """
    Fields.validate_function(data)

    parameters = data["parameters"]
    if not isinstance(parameters, dict):
        raise FunctionsParserError(
            f"Expected 'parameters' of function '{data['name']}' "
            f"to be an object, got {type(parameters).__name__}."
        )

    parsed_parameters = []

    for parameter_name, parameter_data in parameters.items():
        if not isinstance(parameter_data, dict):
            raise FunctionsParserError(
                f"Expected parameter '{parameter_name}' to be an object "
                f"with 'type' key, got {type(parameter_data).__name__}."
            )
        try:
            parameter = Parameter(
                name=parameter_name,
                type=parameter_data["type"],
            )
            parsed_parameters.append(parameter)
        except ValidationError as e:
            raise FunctionsParserError(format_validation_error(e)) from e
        except KeyError as e:
            raise FunctionsParserError(
                f"Expected key {e} for parameter '{parameter_name}' type."
            ) from e
    returns = data["returns"]
    if not isinstance(returns, dict):
        raise FunctionsParserError(
            f"Expected 'returns' of function '{data['name']}' "
            f"to be an object with 'type' key, got {type(returns).__name__}."
        )

    try:
        return Function(
            name=data["name"],
            description=data["description"],
            parameters=parsed_parameters,
            return_type=returns["type"]
        )
    except ValidationError as e:
        raise FunctionsParserError(format_validation_error(e)) from e
    except KeyError as e:
        raise FunctionsParserError(
            f"Expected key {e} for return type."
        ) from e


def _transform_dict_to_model(
        json_data: list[dict[str, Any]]
) -> list[Function]:
    """Convert function definitions into Function models.

    Args:
        json_data: List of function definitions.

    Returns:
        List of parsed Function models.

    Raises:
        FunctionsParserError: If the data is not a non-empty list,
            a function name is duplicated or a definition is invalid.
    """
    if not isinstance(json_data, list):
        raise FunctionsParserError(
            "Expected a JSON array of function definitions, "
            f"got {type(json_data).__name__}."
        )
    if not json_data:
        raise FunctionsParserError("No functions found: the list is empty.")

    functions = []
    names = set()
    for item in json_data:
        if not isinstance(item, dict):
            raise FunctionsParserError(
                "Expected a function definition object, "
                f"got {type(item).__name__}: {item!r}."
            )
        function = _parse_function(item)
        if function.name in names:
            raise FunctionsParserError(
                f"Duplicate function name: '{function.name}'")
        names.add(function.name)
        functions.append(function)
    return functions


def read_functions_file(file_path: str) -> list[Function]:
    """Read and parse function definitions from a JSON file.

    Args:
        file_path: Path to the JSON file.

    Returns:
        List of parsed Function models.

    Raises:
        FileError: If the file cannot be accessed.
        FunctionsParserError: If the JSON or function definitions
            are invalid.
    """
    try:
        with open(file_path) as f:
            jsons = load(f, object_pairs_hook=check_duplicates)
        functions = _transform_dict_to_model(jsons)
        return functions
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        raise FileError(str(e))
    except JSONDecodeError as e:
        raise FunctionsParserError(f"Incorrect JSON format: {e}")
    except ValueError as e:
        raise FunctionsParserError(f"Duplicate key in JSON: {e}")
    except KeyError as e:
        raise FunctionsParserError(f"{e}")
