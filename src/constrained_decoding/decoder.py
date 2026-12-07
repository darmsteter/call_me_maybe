import heapq

from llm_sdk import Small_LLM_Model

from .constrained_decoding import JSONParser, StateJSON

# Bytes of a multi-byte UTF-8 char decoded on their own turn into this.
BROKEN_CHAR = "�"
# How many best tokens to check before falling back to sorting everything.
TOP_K = 100


def build_token_strings(model: Small_LLM_Model) -> list[str]:
    """Decode every token id once, so each step only does list lookups.

    The size comes from the logits: Qwen3 has more logits than tokenizer
    entries, and the extra ids decode to an empty string.
    """
    probe_ids = model.encode("{")[0].tolist()
    vocab_size = len(model.get_logits_from_input_ids(probe_ids))
    return [model.decode([i]) for i in range(vocab_size)]


def _first_allowed(parser: JSONParser, token_ids: list[int],
                   token_strings: list[str]) -> int | None:
    for token_id in token_ids:
        text = token_strings[token_id]
        if not text or BROKEN_CHAR in text:
            continue
        if parser.accepts(text):
            return token_id
    return None


def pick_token(parser: JSONParser, logits: list[float],
               token_strings: list[str]) -> int | None:
    """Best-scoring token the FSM accepts (greedy over the allowed set)."""
    ranked = heapq.nlargest(TOP_K, range(len(logits)), key=logits.__getitem__)
    token_id = _first_allowed(parser, ranked, token_strings)
    if token_id is not None:
        return token_id
    everything = sorted(range(len(logits)), key=logits.__getitem__,
                        reverse=True)
    return _first_allowed(parser, everything[TOP_K:], token_strings)


def _feed_forced(parser: JSONParser) -> bool:
    """Feed every continuation the parser already knows, without the model.

    Returns True if anything was fed.
    """
    fed = False
    forced = parser.forced_text()
    while forced is not None and parser.accepts(forced):
        parser.feed(forced)
        fed = True
        forced = parser.forced_text()
    return fed


def generate(model: Small_LLM_Model, prompt_ids: list[int],
             parser: JSONParser, token_strings: list[str],
             max_new_tokens: int) -> str:
    input_ids = list(prompt_ids)

    for _ in range(max_new_tokens):
        if _feed_forced(parser):
            generated_ids = model.encode(parser.generated_text)[0].tolist()
            input_ids = prompt_ids + generated_ids
        if parser.state in (StateJSON.COMPLETE, StateJSON.INVALID):
            break
        logits = model.get_logits_from_input_ids(input_ids)
        token_id = pick_token(parser, logits, token_strings)
        if token_id is None:
            break
        parser.feed(token_strings[token_id])
        # The parser writes text on its own (keys, prompt, closing braces),
        # so the model must see the parser's text, not only its own tokens.
        generated_ids = model.encode(parser.generated_text)[0].tolist()
        input_ids = prompt_ids + generated_ids

    return parser.generated_text
