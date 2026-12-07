from llm_sdk import Small_LLM_Model

from .parser import FunctionCallParser, ParserState
from .token_selector import pick_token


def _consume_forced_text(parser: FunctionCallParser) -> bool:
    """Feed all currently available forced text into the parser.

    Repeatedly retrieves text that can be added without model
    generation, validates it and feeds it to the parser.

    Args:
        parser: JSON parser representing the current parsing state.

    Returns:
        True if any text was added, False otherwise.
    """

    text_added = False
    forced_text = parser.get_forced_text()
    while forced_text is not None and parser.accepts(forced_text):
        parser.process_text(forced_text)
        text_added = True
        forced_text = parser.get_forced_text()
    return text_added


def generate(model: Small_LLM_Model, prompt_ids: list[int],
             parser: FunctionCallParser, token_strings: list[str],
             max_new_tokens: int) -> str:
    """Generate JSON text using constrained decoding.

    Repeatedly selects tokens based on model logits and validates
    them against the current JSON parser state. Automatically feeds
    forced text when available and stops when the parser reaches
    a terminal state, no valid token is found, or the iteration
    limit is reached.

    Args:
        model: Language model used to generate tokens.
        prompt_ids: Token IDs of the input prompt.
        parser: JSON parser tracking the generated text and its state.
        token_strings: Decoded text corresponding to each token ID.
        max_new_tokens: Maximum number of generation iterations.

    Returns:
        The generated JSON text, which may be incomplete if
        generation stops before reaching the COMPLETE state.
    """

    input_ids = list(prompt_ids)

    for _ in range(max_new_tokens):
        if _consume_forced_text(parser):
            generated_ids = model.encode(parser.generated_text)[0].tolist()
            input_ids = prompt_ids + generated_ids
        if parser.state in (ParserState.COMPLETE, ParserState.INVALID):
            break
        logits = model.get_logits_from_input_ids(input_ids)
        token_id = pick_token(parser, logits, token_strings)
        if token_id is None:
            break
        parser.process_text(token_strings[token_id])
        generated_ids = model.encode(parser.generated_text)[0].tolist()
        input_ids = prompt_ids + generated_ids

    return parser.generated_text
