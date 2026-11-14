"""Ch. 7's partial freezes: run the real model with its norms' scales, or its attention
patterns, or both, held at their values on one prompt. Chapter-local, not lab; the full
freeze is what lab.transcoder.attribution_graph computes in.

    frozen(model, ids, norms=True, attention=True)   a context manager
"""
import contextlib

import torch


def _record(model, ids):
    std, pattern, handles = {}, {}, []
    norms = [(f"n1.{b}", blk.norm1) for b, blk in enumerate(model.blocks)]
    norms += [(f"n2.{b}", blk.norm2) for b, blk in enumerate(model.blocks)]
    norms.append(("final", model.norm))
    for name, norm in norms:
        handles.append(norm.register_forward_pre_hook(
            lambda _m, a, name=name, norm=norm: std.__setitem__(
                name, (a[0].var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt())))
    for b, blk in enumerate(model.blocks):
        att = blk.attention

        def pat(_m, a, att=att, b=b):
            x, T = a[0], a[0].shape[1]
            s = att.split(att.query(x)) @ att.split(att.key(x)).transpose(-2, -1)
            s = (s / att.head_d**0.5).masked_fill(att.future[:T, :T], float("-inf"))
            pattern[b] = s.softmax(-1)

        handles.append(att.register_forward_pre_hook(pat))
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()
    return norms, std, pattern


@contextlib.contextmanager
def frozen(model, ids, norms=True, attention=True):
    """While open, the model computes with the norms' scales (norms) and the attention
    patterns (attention) it had on ids; everything else is recomputed."""
    named, std, pattern = _record(model, ids)
    handles = []
    if norms:
        for name, norm in named:
            handles.append(norm.register_forward_hook(
                lambda _m, a, _o, name=name, norm=norm: (a[0] - a[0].mean(-1, keepdim=True))
                / std[name] * norm.weight + norm.bias))
    if attention:
        for b, blk in enumerate(model.blocks):
            att = blk.attention

            def mix(_m, a, _o, att=att, b=b):
                B, T, d = a[0].shape
                z = pattern[b] @ att.split(att.value(a[0]))
                return att.out(z.transpose(1, 2).reshape(B, T, d))

            handles.append(att.register_forward_hook(mix))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
