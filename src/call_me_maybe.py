import sys

from llm_sdk import Small_LLM_Model

from .data_parser import read_functions_file, read_requests_file
from .enums import DefaultFiles, Flags
from .errors import (
    FileError,
    FunctionsParserError,
    ModelError,
    RequestParserError,
    RunningError,
)
from .file_access import check_files_access
from .output import ConsoleReporter, output_json, status
from .prompt import process_requests


MODEL_NAME = "Qwen/Qwen3-0.6B"

USAGE = (
    "Usage: uv run python -m src "
    "[--functions_definition <function_definition_file>] "
    "[--input <input_file>] "
    "[--output <output_file>]"
)


def parse_arguments(
    files: dict[Flags, str],
    arguments: list[str],
) -> dict[Flags, str]:
    """Parse command-line arguments and update file paths.

    Args:
        files: Default file paths for each supported flag.
        arguments: Command-line arguments without the program name.

    Returns:
        File paths with user-provided values replacing defaults.

    Raises:
        RunningError: If an argument is invalid, duplicated,
            or missing its value.
    """
    appeared_arguments: set[Flags] = set()
    i = 0

    while i < len(arguments):
        argument = arguments[i]

        try:
            flag = Flags(argument)
        except ValueError as e:
            raise RunningError(
                f"Incorrect flag for running program: {argument}."
            ) from e

        if flag in appeared_arguments:
            raise RunningError(f"Flag '{argument}' appeared more than once.")

        if i + 1 >= len(arguments):
            raise RunningError(f"Missing value for flag '{argument}'.")

        value = arguments[i + 1]

        if value in {item.value for item in Flags}:
            raise RunningError(f"Missing value for flag '{argument}'.")

        files[flag] = value
        appeared_arguments.add(flag)
        i += 2

    return files


def main() -> None:
    """Run the function calling application."""
    files = {
        Flags.FUNCTIONS_DEFINITION: DefaultFiles.FUNCTIONS_DEFINITION.value,
        Flags.INPUT: DefaultFiles.INPUT.value,
        Flags.OUTPUT: DefaultFiles.OUTPUT.value,
    }

    try:
        parse_arguments(files, sys.argv[1:])
        check_files_access(
            files[Flags.FUNCTIONS_DEFINITION], files[Flags.INPUT],
            files[Flags.OUTPUT],
        )

        functions = read_functions_file(files[Flags.FUNCTIONS_DEFINITION])
        requests = read_requests_file(files[Flags.INPUT])

        reporter = ConsoleReporter()
        status(f"Loading model {MODEL_NAME}...")
        try:
            model = Small_LLM_Model(model_name=MODEL_NAME)
        except Exception as e:
            raise ModelError(
                f"Failed to load model {MODEL_NAME}: {e}"
            ) from e

        reporter.start_run(MODEL_NAME, len(requests), len(functions))
        results = process_requests(model, functions, requests, reporter)
        output_json(results, files[Flags.OUTPUT])
        reporter.finish_run(files[Flags.OUTPUT])

    except FunctionsParserError as e:
        print(f"Function parser error: {e}")
    except RequestParserError as e:
        print(f"Request parser error: {e}")
    except FileError as e:
        print(f"File error: {e}")
    except RunningError as e:
        print(f"{e}\n{USAGE}")
    except ModelError as e:
        print(f"Model error: {e}")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    # except Exception as e:
    #     print(f"Something went wrong: {e}")
