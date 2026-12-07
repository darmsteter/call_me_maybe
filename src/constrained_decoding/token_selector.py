import heapq

from .parser import FunctionCallParser

INITIAL_CANDIDATES_COUNT = 100


def _first_allowed(parser: FunctionCallParser, token_ids: list[int],
                   token_strings: list[str]) -> int | None:
    """Find the first token that is accepted by the JSON parser.

    Checks candidate tokens in the given order, skipping empty strings.
    Returns the ID of the first token that can be added to the
    current JSON structure.

    Args:
        parser: JSON parser representing the current parsing state.
        token_ids: Candidate token IDs to check.
        token_strings: Decoded text corresponding to each token ID.

    Returns:
        The ID of the first allowed token, or None if no candidate
        is accepted.
    """
    for token_id in token_ids:
        text = token_strings[token_id]
        if not text:
            continue
        if parser.accepts(text):
            return token_id
    return None


def pick_token(parser: FunctionCallParser, logits: list[float],
               token_strings: list[str]) -> int | None:
    """Select the highest-ranked token accepted by the JSON parser.

    First checks the top 100 tokens ranked by their logits.
    If none of them is accepted, checks the remaining tokens
    in descending order of logits.

    Args:
        parser: JSON parser representing the current parsing state.
        logits: Model scores for all tokens in the vocabulary.
        token_strings: Decoded text corresponding to each token ID.

    Returns:
        The ID of the highest-ranked allowed token, or None
        if no valid token is found.
    """

    top_candidates = heapq.nlargest(
        INITIAL_CANDIDATES_COUNT,
        range(len(logits)), key=lambda candidate_id: logits[candidate_id]
    )
    allowed_token_id = _first_allowed(parser, top_candidates, token_strings)
    if allowed_token_id is not None:
        return allowed_token_id
    ranked_token_ids = sorted(
        range(len(logits)),
        key=lambda candidate_id: logits[candidate_id],
        reverse=True
    )
    return _first_allowed(
        parser,
        ranked_token_ids[INITIAL_CANDIDATES_COUNT:],
        token_strings
    )
