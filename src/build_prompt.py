from llm_sdk import Small_LLM_Model
import time
from json import loads

def build_functions_message(functions):
    functions_message = "Available functions:\n\n"

    for fun in functions:
        functions_message += f"Function: {fun.name}\n"
        functions_message += f"Description: {fun.description}\n"
        functions_message += "Parameters:\n"

        for parameter in fun.parameters:
            functions_message += f"- {parameter.name} ({parameter.type})\n"

        functions_message += f"Returns: {fun.return_type}\n\n"

    return functions_message

def build_prompt(fun_message, test_prompt):
    message = (
        "You are a function calling assistant.\n\n"
        f"{fun_message}\n"
        f"User request:\n{test_prompt.prompt}\n\n"
        "Select the most appropriate function and extract its arguments.\n"
        "Return the function name and its arguments in JSON format.\n"
        "JSON:"
    )
    return message

EOS_IDS = {151643, 151645}


def generate(model, input_ids, max_new_tokens):
    text = ""
    depth = 0
    started = False
    in_string = False
    escaped = False

    for _ in range(max_new_tokens):
        logits = model.get_logits_from_input_ids(input_ids)
        next_token_id = max(range(len(logits)), key=lambda i: logits[i])
        if next_token_id in EOS_IDS:
            break
        input_ids.append(next_token_id)

        for ch in model.decode([next_token_id]):
            text += ch
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
                started = True
            elif ch == "}" and started:
                depth -= 1
                if depth == 0:
                    return text[text.index("{"):]

    return text.strip()


def test_functions(functions, tests):
    fun_message = build_functions_message(functions)
    model = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
    start = time.time()
    for test in tests:
        start_each = time.time()
        prompt = build_prompt(fun_message, test)
        input_ids = model.encode(prompt)[0].tolist()
        result = generate(model, input_ids, 50)
        data = loads(result)
        print(test, result)
        print("\n\n")
        end_each = time.time()
        print(f"finish {end_each - start_each} seconds")
    end = time.time()
    print(f"Execution time: {end - start:.4f} seconds")