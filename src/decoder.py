from .constrained_decoding.parser import StateJSON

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
