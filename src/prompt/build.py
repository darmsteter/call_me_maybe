from json import loads
from time import perf_counter
from typing import Any

from ..constrained_decoding import (
    FunctionCallParser,
    ParserState,
    build_token_strings,
    generate,
)
from ..data_parser import Function, Prompt

MAX_NEW_TOKENS = 100


def _format_function_definitions(functions: list[Function]) -> str:
    """Format function definitions as text for the model prompt.

    Args:
        functions: Available function definitions.

    Returns:
        Formatted function definitions.
    """
    lines = ["Available functions:", ""]

    for function in functions:
        lines.append(f"Function: {function.name}\n")
        lines.append(f"Description: {function.description}\n")
        lines.append("Parameters:\n")

        for parameter in function.parameters:
            lines.append(f"- {parameter.name} ({parameter.type})\n")

        lines.append(f"Returns: {function.return_type}\n\n")

    return "\n".join(lines)


def _build_prompt(function_definitions: str, user_request: Prompt) -> str:
    return (
        "You are a function calling assistant.\n\n"
        f"{function_definitions}\n"
        f"User request:\n{user_request.prompt}\n\n"
        "Select the most appropriate function and extract its arguments.\n"
        "Return the function name and its arguments in JSON format.\n"
        "Copy string values exactly from the request. For regex "
        "parameters use Python regex syntax, e.g. \\d+ for digits, "
        "[abc] for a set of characters.\n"
        "JSON:"
    )


def process_requests(
        model: Any,
        functions: list[Function],
        requests: list[Prompt]
) -> list[Any]:
    """Process user requests and generate function calls.

    Args:
        model: Language model used for generation.
        functions: Available function definitions.
        requests: User requests to process.

    Returns:
        List of successfully generated function calls.
    """

    function_definitions = _format_function_definitions(functions)
    token_strings = build_token_strings(model)

    start_time = perf_counter()

    results = []

    for request in requests:
        request_start = perf_counter()

        prompt = _build_prompt(function_definitions, request)
        prompt_ids = model.encode(prompt)[0].tolist()

        parser = FunctionCallParser(functions, request.prompt)

        result = generate(
            model,
            prompt_ids,
            parser,
            token_strings,
            MAX_NEW_TOKENS
        )

        if parser.state != ParserState.COMPLETE:
            print(request, f"failed ({parser.state.name}): {result}")
            print()
            continue

        data = loads(result)
        results.append(data)

        print(request, result)

        elapsed = perf_counter() - request_start
        print(f"Finished in {elapsed:.2f} seconds")
        print()
    total_elapsed = perf_counter() - start_time
    print(f"Execution time: {total_elapsed:.2f} seconds")

    return results
