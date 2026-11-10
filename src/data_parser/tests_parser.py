from ..errors import TestsParserError, FileError

from .models import Prompt
from .utils import check_duplicates

from json import load, JSONDecodeError

def _transform_dict_to_model(dict) -> list[Prompt]:
    prompts = []
    for data in dict:
        if set(data.keys()) != {"prompt"}:
            if not data:
                raise TestsParserError(f"Expected 'prompt' key, got no keys.")
            raise TestsParserError(f"Expected only 'prompt' key, got: {set(data.keys())}.")
        prompt = Prompt(prompt=data["prompt"])
        prompts.append(prompt)
    return prompts

def read_tests_file(file_path):
    try:
        with open(file_path) as f:
            jsons = load(f, object_pairs_hook=check_duplicates)
        functions = _transform_dict_to_model(jsons)
        return functions
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        raise FileError(str(e))
    except JSONDecodeError as e:
        raise TestsParserError(f"Incorrect JSON format: {e}")
    except ValueError as e:
        raise TestsParserError(f"Duplicate key in JSON: {e}")
    except KeyError as e:
        raise TestsParserError(str(e))