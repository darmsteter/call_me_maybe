from json import loads
from typing import Any
from llm_sdk import Small_LLM_Model

from ..constrained_decoding import (
    FunctionCallParser,
    ParserState,
    build_token_strings,
    generate,
)
from ..data_parser import Function, Prompt
from ..output import ConsoleReporter, status, on_text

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
        lines.append(f"Function: {function.name}")
        lines.append(f"Description: {function.description}")
        lines.append("Parameters:")
        for parameter in function.parameters:
            lines.append(f"- {parameter.name} ({parameter.type})")
        lines.append(f"Returns: {function.return_type}")
        lines.append("")

    return "\n".join(lines) + "\n"


def _build_prompt(function_definitions: str, user_request: Prompt) -> str:
    """Build the prompt used to generate a function call.

    Combines function definitions and the user's request with instructions
    for selecting a function and extracting its arguments.

    Args:
        function_definitions: Available function definitions.
        user_request: User request to process.

    Returns:
        A formatted prompt instructing the model to generate
        a JSON function call.
    """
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
        model: Small_LLM_Model,
        functions: list[Function],
        requests: list[Prompt],
        reporter: ConsoleReporter,
) -> list[Any]:
    """Process user requests and generate function calls.

    Args:
        model: Language model used for generation.
        functions: Available function definitions.
        requests: User requests to process.
        reporter: Reporter displaying the progress and the generation.

    Returns:
        List of successfully generated function calls.
    """
    function_definitions = _format_function_definitions(functions)
    status("Decoding model vocabulary...")
    token_strings = build_token_strings(model)

    results = []

    for index, request in enumerate(requests, start=1):
        reporter.start_request(index, request.prompt)

        prompt = _build_prompt(function_definitions, request)
        prompt_ids = model.encode(prompt)[0].tolist()

        parser = FunctionCallParser(
            function_definitions=functions, request=request.prompt
        )

        result = generate(
            model,
            prompt_ids,
            parser,
            token_strings,
            MAX_NEW_TOKENS,
            on_text=on_text,
        )

        if parser.state != ParserState.COMPLETE:
            reporter.finish_request(None, f"(parser state: {parser.state.name})")
            results.append({"prompt": request.prompt, "name": None, "parameters": {}})
            continue

        data = loads(result)
        results.append(data)
        reporter.finish_request(data)

    return results
