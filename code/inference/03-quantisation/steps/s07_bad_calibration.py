import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val[:65_537]
calibration = load_corpus("base").train[:32 * 128].view(32, 128)  # training text, never the evaluation text
layers = [model.head] + [layer for block in model.blocks for layer in (
    block.attention.query, block.attention.key, block.attention.value, block.attention.out,
    block.feed_forward[0], block.feed_forward[2])]  # every Linear: 25 inputs to round


def observe(layers, data):
    """The range of each layer's input over the calibration data."""
    ranges = {}

    def record(module, args):
        low, high = ranges.get(module, (float("inf"), float("-inf")))
        ranges[module] = min(low, args[0].min().item()), max(high, args[0].max().item())
    hooks = [layer.register_forward_pre_hook(record) for layer in layers]
    with torch.no_grad():
        model(data)
    for hook in hooks:
        hook.remove()
    return ranges


def quantise_input(layer, low, high, bits=8):
    """From now on, round the layer's input to bits-bit levels over [low, high], clipping outside it."""
    scale = (high - low) / (2**bits - 1)
    return layer.register_forward_pre_hook(
        lambda module, args: (torch.round((args[0].clamp(low, high) - low) / scale) * scale + low,))


print(f"float: loss {full_loss(model, val):.4f}")
for name, data in [("32 windows of training text", calibration),
                   ("one sentence", torch.tensor([tok.encode("The old house stood at the end of the lane.")])),
                   ("one token", torch.tensor([tok.encode("The")]))]:
    ranges = observe(layers, data)
    hooks = [quantise_input(layer, *ranges[layer]) for layer in layers]
    low, high = ranges[model.head]
    print(f"{name:27s} head input {low:6.2f} to {high:5.2f}, loss {full_loss(model, val):.4f}")
    for hook in hooks:
        hook.remove()
