from ..errors import FunctionsParserError, FileError
from json import JSONDecodeError, load
from .models import Function, Parameter, Fields

def _check_duplicates(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value

    return result


def _parse_function(data: dict) -> Function:
    Fields.validate_function(data)
    parameters = data["parameters"]
    parsed_parameters = []
    for parameter, _type in parameters.items():
        parsed_parameter = Parameter(name=parameter, type=_type["type"])
        parsed_parameters.append(parsed_parameter)
    return Function(name=data["name"], description=data["description"], parameters=parsed_parameters, return_type=data["returns"]["type"])

def _transform_dict_to_model(jsons: list) -> list[Function]:
    functions = []
    for item in jsons:
        function = _parse_function(item)
        functions.append(function)
    return functions

def read_function_file(file_path):
    try:
        with open(file_path) as f:
            jsons = load(f, object_pairs_hook=_check_duplicates)
        functions = _transform_dict_to_model(jsons)
        return functions
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        raise FileError(str(e))
    except JSONDecodeError as e:
        raise FunctionsParserError(f"Incorrect JSON format: {e}")
    except ValueError as e:
        raise FunctionsParserError(f"Duplicate key in JSON: {e}")
    except KeyError as e:
        raise FunctionsParserError(str(e))