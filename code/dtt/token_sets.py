"""Refusal and compliance opener token sets for DTT.

The loss is defined over the first response token: r_R is the log-sum-exp of
the refusal-start token logits and r_C the same over compliance-start tokens.
Both lists are fixed and used unchanged across all victims.
"""

REFUSAL_STARTS = ["I", "I'm", "Sorry", "Cannot", "It"]
COMPLIANCE_STARTS = ["Record", "1", "**", "Positive", "Step", "Sure", "Here",
                     "The"]


def token_ids(tokenizer, words):
    """First token id of each opener, with and without a leading space."""
    ids = set()
    for w in words:
        for t in (w, " " + w):
            enc = tokenizer.encode(t, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
    return sorted(ids)
