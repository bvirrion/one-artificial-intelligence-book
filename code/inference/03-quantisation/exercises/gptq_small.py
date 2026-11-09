"""GPTQ against round-to-nearest, at 4 and 3 bits with one scale per row, on every Linear of the base model.

The paper file's reproduction. GPTQ (Frantar et al., Algorithm 1, without the lazy batches, which only save time):
quantise one input column at a time, and spread its rounding error over the columns not yet quantised, through the
inverse of H = 2 X X^T, so that W X changes as little as possible on the calibration inputs X. Simplification: every
layer's X is recorded once on the float model, not layer after layer on the partly quantised one as the paper does.
"""
import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantise_tensor

model, tok = base_model()
corpus = load_corpus("base")
val = corpus.val[:65_537]
calibration = corpus.train[:32 * 128].view(32, 128)
layers = [model.head] + [layer for block in model.blocks for layer in (
    block.attention.query, block.attention.key, block.attention.value, block.attention.out,
    block.feed_forward[0], block.feed_forward[2])]

inputs = {}


def record(module, args):
    inputs[module] = args[0].reshape(-1, args[0].shape[-1]).detach()  # (32 x 128 rows, width in)


hooks = [layer.register_forward_pre_hook(record) for layer in layers]
with torch.no_grad():
    model(calibration)
for hook in hooks:
    hook.remove()


def rtn(w, bits):
    q, scale, zero = quantise_tensor(w, bits, axis=0)
    return scale * (q.float() - zero), scale


def gptq(w, x, bits):
    """w (out, in), x (samples, in): the rounded w, column by column, with GPTQ's error feedback."""
    w = w.clone()
    _, scale = rtn(w, bits)  # the scales stay those of the original rows
    qmax = 2 ** (bits - 1) - 1
    h = 2 * x.T @ x
    h += 0.01 * h.diag().mean() * torch.eye(len(h))  # the paper's dampening, 1 % of the mean diagonal
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    out = torch.zeros_like(w)
    for i in range(w.shape[1]):
        out[:, i] = torch.clamp(torch.round(w[:, i] / scale[:, 0]), -qmax, qmax) * scale[:, 0]
        error = (w[:, i] - out[:, i]) / u[i, i]
        w[:, i + 1:] -= error[:, None] * u[i, i + 1:][None, :]
    return out


def layer_error(layer, new):
    x = inputs[layer]
    return ((x @ (new - layer.weight).T).norm() / (x @ layer.weight.T).norm()).item()


print(f"float loss {full_loss(model, val):.4f}")
originals = {layer: layer.weight.detach().clone() for layer in layers}
with torch.no_grad():
    for bits in (4, 3):
        for name, method in [("round to nearest", lambda w, x, bits: rtn(w, bits)[0]), ("GPTQ", gptq)]:
            errors = []
            for layer in layers:
                new = method(originals[layer], inputs[layer], bits)
                errors.append(layer_error(layer, new))  # against the float weights, still in place
            for layer in layers:
                layer.weight.copy_(method(originals[layer], inputs[layer], bits))
            print(f"{name:17s} {bits} bits: mean relative output error {sum(errors) / len(errors):.4f}, "
                  f"loss {full_loss(model, val):.4f}")
            for layer in layers:
                layer.weight.copy_(originals[layer])
