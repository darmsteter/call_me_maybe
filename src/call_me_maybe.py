from .data_parser import read_function_file
from .errors import FunctionsParserError, FileError
from .enums import Flags, DefaultFiles

import sys

def parse_arguments(files):
    appeared_arguments = set()
    i = 1

    while i < len(sys.argv):
        arg = sys.argv[i]

        if arg not in Flags:
            raise


def main():
    try:
        files = {
            Flags.FUNCTIONS_DEFINITION: DefaultFiles.FUNCTIONS_DEFINITION,
            Flags.INPUT: DefaultFiles.INPUT,
            Flags.OUTPUT: DefaultFiles.OUTPUT
        }
        parse_arguments(files)
        functions = read_function_file(files[Flags.FUNCTIONS_DEFINITION])
        for function in functions:
            print(function)
    except FunctionsParserError as e:
        print(e)
    except FileError as e:
        print("Running program: uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]:", e)
    except Exception as e:
        print(e)