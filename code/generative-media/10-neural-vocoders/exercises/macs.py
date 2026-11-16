"""Exercise 7: multiply-adds per output sample of the WaveNet of s04 (run one sample at a time,
as in s05) and of lab.vocoder's Generator, counted from the layer shapes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab import vocoder  # noqa: E402
from s04_tiny_wavenet import WaveNet  # noqa: E402


def conv_macs(module, steps_in):
    """Multiply-adds of a 1-D (transposed) convolution over steps_in input steps."""
    w = module.weight
    return w.numel() * steps_in


net = WaveNet()
per_sample = sum(conv_macs(m, 1) for m in net.modules()
                 if isinstance(m, torch.nn.Conv1d) and m is not net.cond)
per_sample += net.cond.weight.numel() / vocoder.HOP  # the conditioning, once a frame
print(f"WaveNet: {sum(p.numel() for p in net.parameters()):,} parameters, "
      f"{per_sample:,.0f} multiply-adds a sample")
g, frames, length, total = vocoder.Generator(), 1, 1, 0
for m in g.modules():
    if isinstance(m, torch.nn.ConvTranspose1d):
        total += conv_macs(m, length)
        length *= m.stride[0]
    elif isinstance(m, torch.nn.Conv1d):
        total += conv_macs(m, length)
print(f"Generator: {sum(p.numel() for p in g.parameters()):,} parameters, "
      f"{total / vocoder.HOP:,.0f} multiply-adds a sample")
