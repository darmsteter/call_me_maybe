from ..errors import RequestParserError, FileError

from .models import Prompt
from .utils import check_duplicates

from json import load, JSONDecodeError

def _transform_dict_to_model(jsons_dict) -> list[Prompt]:
    prompts = []
    for data in jsons_dict:
        if set(data.keys()) != {"prompt"}:
            if not data:
                raise RequestParserError(f"Expected 'prompt' key, got no keys.")
            raise RequestParserError(f"Expected only 'prompt' key, got: {set(data.keys())}.")
        prompt = Prompt(prompt=data["prompt"])
        prompts.append(prompt)
    return prompts

def read_requests_file(file_path):
    try:
        with open(file_path) as f:
            jsons = load(f, object_pairs_hook=check_duplicates)
        functions = _transform_dict_to_model(jsons)
        return functions
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        raise FileError(str(e))
    except JSONDecodeError as e:
        raise RequestParserError(f"Incorrect JSON format: {e}")
    except ValueError as e:
        raise RequestParserError(f"Duplicate key in JSON: {e}")
    except KeyError as e:
        raise RequestParserError(str(e))