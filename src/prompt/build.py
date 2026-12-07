from ..constrained_decoding import FunctionCallParser, ParserState
from ..constrained_decoding import build_token_strings, generate

import time
from json import loads

MAX_NEW_TOKENS = 100

def _format_function_definitions(functions):
    functions_message = "Available functions:\n\n"

    for fun in functions:
        functions_message += f"Function: {fun.name}\n"
        functions_message += f"Description: {fun.description}\n"
        functions_message += "Parameters:\n"

        for parameter in fun.parameters:
            functions_message += f"- {parameter.name} ({parameter.type})\n"

        functions_message += f"Returns: {fun.return_type}\n\n"

    return functions_message

def _build_prompt(function_definitions, user_request):
    message = (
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
    return message


def process_requests(model, functions, requests):
    function_definitions = _format_function_definitions(functions)
    token_strings = build_token_strings(model)
    start = time.time()
    json_list = []
    for request in requests:
        start_each = time.time()
        prompt = _build_prompt(function_definitions, request)
        prompt_ids = model.encode(prompt)[0].tolist()
        parser = FunctionCallParser(functions, request.prompt)
        result = generate(model, prompt_ids, parser, token_strings,
                          MAX_NEW_TOKENS)
        if parser.state != ParserState.COMPLETE:
            print(request, f"failed ({parser.state.name}): {result}")
            print()
            continue
        data = loads(result)
        json_list.append(data)
        print(request, result)
        end_each = time.time()
        print(f"finish {(end_each - start_each):.2f} seconds")
        print()
    end = time.time()
    print(f"Execution time: {end - start:.2f} seconds")
    return json_list
