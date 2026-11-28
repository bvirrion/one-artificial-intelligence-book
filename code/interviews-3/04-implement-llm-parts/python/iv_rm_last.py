

def last_token_scores(values, mask):
    """A reward model scores a sequence by its value at the last real token.
    values (B, T) from the value head, mask (B, T) True on real tokens; padding
    may be on the left or on the right."""
    T = mask.shape[1]
    last = T - 1 - mask.flip(1).int().argmax(1)  # position of the last True per row
    return values.gather(1, last[:, None]).squeeze(1)
