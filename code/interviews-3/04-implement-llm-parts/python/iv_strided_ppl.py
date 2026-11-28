import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def strided_nll(model, ids, context, stride):
    """Mean negative log-likelihood of a long sequence ids (N,), with windows of at
    most `context` tokens moved by `stride`: each window scores only the tokens no
    earlier window scored, so every token is scored once, with up to context - 1
    tokens before it."""
    assert 0 < stride < context, "a window must hold the new tokens and one before"
    total, scored = 0.0, 1  # token 0 has no context and is never scored
    while scored < len(ids):
        end = min(scored + stride, len(ids))  # score tokens scored .. end - 1
        begin = max(0, end - context)
        window = ids[begin:end][None]
        logp = F.log_softmax(model(window)[0, :-1], -1)  # predicts window[1:]
        new = end - scored  # the last `new` targets are the unscored ones
        tgt = window[0, 1:][-new:]
        total -= logp[-new:].gather(1, tgt[:, None]).sum().item()
        scored = end
    return total / (len(ids) - 1), math.exp(total / (len(ids) - 1))
