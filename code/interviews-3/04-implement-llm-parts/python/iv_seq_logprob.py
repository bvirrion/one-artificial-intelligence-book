

def sequence_logprob(logits, ids, mask):
    """Sum of log p(ids[t] | ids[:t]) over the positions where mask is 1.
    logits (B, T, V) come from running the model on ids (B, T): position t - 1
    predicts token t, so the first token is never scored."""
    logp = logits[:, :-1].log_softmax(-1)
    tok = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)  # (B, T - 1)
    return (tok * mask[:, 1:]).sum(-1)
