from ..errors import FunctionsParserError, FileError
from ..enums import Fields

from .models import Function, Parameter
from .utils import check_duplicates

from json import load, JSONDecodeError

from pydantic import ValidationError

def _parse_function(data: dict) -> Function:
    Fields.validate_function(data)
    parameters = data["parameters"]
    parsed_parameters = []
    parameter = ""
    try:
        for parameter, _type in parameters.items():
            parsed_parameter = Parameter(name=parameter, type=_type["type"])
            parsed_parameters.append(parsed_parameter)
    except ValidationError as e:
        raise FunctionsParserError(e)
    except KeyError as e:
        raise FunctionsParserError(f"Expected key {e} for parameter '{parameter}' type.")
    try:
        return Function(
            name=data["name"],
            description=data["description"],
            parameters=parsed_parameters,
            return_type=data["returns"]["type"]
        )
    except KeyError as e:
        raise FunctionsParserError(f"Expected key {e} for return type.")

def _transform_dict_to_model(jsons: list) -> list[Function]:
    functions = []
    names = set()
    for item in jsons:
        function = _parse_function(item)
        if function.name in names:
            raise FunctionsParserError(
                f"Duplicate function name: '{function.name}'")
        names.add(function.name)
        functions.append(function)
    return functions

def read_functions_file(file_path):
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