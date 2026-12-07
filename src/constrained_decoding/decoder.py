from enum import Enum, auto
from os.path import commonprefix
from typing import Callable

from llm_sdk import Small_LLM_Model

from .parser import FunctionCallParser, ParserState
from .token_selector import pick_token


class TextSource(Enum):
    """Represent who produced a fragment of the generated text.

    FORCED: Text inserted by the parser without asking the model.
    LLM: Text taken from a token chosen by the model.
    AUTO: Text completed by the parser after the model's choice
        made the continuation unambiguous.
    """

    FORCED = auto()
    LLM = auto()
    AUTO = auto()


TextCallback = Callable[[str, TextSource], None]
"""Callback receiving (new_text, source) for each generation step."""


def _report_new_text(callback: TextCallback | None, before: str, after: str,
                     token_text: str | None) -> None:
    """Report the text added during one generation step.

    Used only for visualization. The parser sometimes rewrites the end
    of the text (e.g. it normalizes numbers); such rewrites are ignored
    here and do not affect the generated result.

    Args:
        callback: Function receiving the new text, or None.
        before: Generated text before the step.
        after: Generated text after the step.
        token_text: Text of the token chosen by the model, or None
            if the step consisted of forced text only.
    """

    if callback is None:
        return
    new_text = after[len(before):]

    if token_text is None:
        callback(new_text, TextSource.FORCED)
        return

    # Characters matching the model's token are the model's choice,
    # the rest was completed by the parser.
    matched = len(commonprefix([new_text, token_text.lstrip()]))
    callback(new_text[:matched], TextSource.LLM)
    callback(new_text[matched:], TextSource.AUTO)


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
             max_new_tokens: int,
             on_text: TextCallback | None = None) -> str:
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
        on_text: Optional callback notified about every change of the
            generated text and its source, used for visualization.

    Returns:
        The generated JSON text, which may be incomplete if
        generation stops before reaching the COMPLETE state.
    """

    input_ids = list(prompt_ids)

    for _ in range(max_new_tokens):
        before = parser.generated_text
        if _consume_forced_text(parser):
            _report_new_text(on_text, before, parser.generated_text, None)
            generated_ids = model.encode(parser.generated_text)[0].tolist()
            input_ids = prompt_ids + generated_ids
        if parser.state in (ParserState.COMPLETE, ParserState.INVALID):
            break
        logits = model.get_logits_from_input_ids(input_ids)
        token_id = pick_token(parser, logits, token_strings)
        if token_id is None:
            break
        before = parser.generated_text
        parser.process_text(token_strings[token_id])
        _report_new_text(on_text, before, parser.generated_text,
                         token_strings[token_id])
        generated_ids = model.encode(parser.generated_text)[0].tolist()
        input_ids = prompt_ids + generated_ids

    return parser.generated_text
