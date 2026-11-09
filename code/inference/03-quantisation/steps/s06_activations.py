import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val[:65_537]
calibration = load_corpus("base").train[:32 * 128].view(32, 128)  # training text, never the evaluation text
layer = model.blocks[3].feed_forward[2]  # its input is the GELU's output, 512 wide


def observe(layer, data):
    """The range of the layer's input over the calibration data."""
    seen = []
    hook = layer.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    with torch.no_grad():
        model(data)
    hook.remove()
    seen = torch.cat([s.flatten() for s in seen])
    return seen.min().item(), seen.max().item()


def quantise_input(layer, low, high, bits=8):
    """From now on, round the layer's input to bits-bit levels over [low, high], clipping outside it."""
    scale = (high - low) / (2**bits - 1)
    return layer.register_forward_pre_hook(
        lambda module, args: (torch.round((args[0].clamp(low, high) - low) / scale) * scale + low,))


low, high = observe(layer, calibration)
print(f"calibrated range of the input: {low:.3f} to {high:.3f}")
base = full_loss(model, val)
hook = quantise_input(layer, low, high)
print(f"loss {base:.4f} with float inputs, {full_loss(model, val):.4f} with 8-bit inputs")
hook.remove()
