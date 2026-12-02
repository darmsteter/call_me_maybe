from llm_sdk import Small_LLM_Model

from .data_parser import read_functions_file, read_requests_file
from .errors import FunctionsParserError, FileError, RunningError
from .enums import Flags, DefaultFiles
from .build_prompt import process_requests

import sys

def parse_arguments(files):
    appeared_arguments = set()
    i = 1

    while i < len(sys.argv):
        arg = sys.argv[i]

        if arg not in Flags:
            raise RunningError(f"Incorrect flag for running program: {arg}.")
        if arg in appeared_arguments:
            raise RunningError(f"Flag '{arg}' appeared more than once.")
        appeared_arguments.add(arg)
        files[arg] = sys.argv[i + 1]
        i += 2
    return files


def main():
    try:
        files = {
            Flags.FUNCTIONS_DEFINITION: DefaultFiles.FUNCTIONS_DEFINITION,
            Flags.INPUT: DefaultFiles.INPUT,
            Flags.OUTPUT: DefaultFiles.OUTPUT
        }
        parse_arguments(files)

        functions = read_functions_file(files[Flags.FUNCTIONS_DEFINITION])
        tests = read_requests_file(files[Flags.INPUT])

        model = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")

        process_requests(model, functions, tests)
    except FunctionsParserError as e:
        print(e)
    except FileError as e:
        print("Running program: uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]:", e)
    except RunningError as e:
        print(e, "Running program: uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]")
    except Exception as e:
        print(e)