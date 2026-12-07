from llm_sdk import Small_LLM_Model


def build_token_strings(model: Small_LLM_Model) -> list[str]:
    """Build a mapping from token IDs to their decoded text.

    Decodes every token in the model's vocabulary separately.
    The resulting list uses token IDs as indices, allowing
    fast lookup of a token's text during constrained decoding.

    Args:
        model: The language model used to encode and decode tokens.

    Returns:
        A list where each index corresponds to a token ID
        and each value contains its decoded text.
    """
    probe_ids = model.encode("{")[0].tolist()
    vocabulary_size = len(model.get_logits_from_input_ids(probe_ids))
    return [model.decode([i]) for i in range(vocabulary_size)]
