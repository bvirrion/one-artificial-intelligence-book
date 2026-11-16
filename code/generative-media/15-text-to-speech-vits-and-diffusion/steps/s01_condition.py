"""The condition of a generative mel decoder: chapter 14's duration model run on the true
durations, so that its frames line up with the real ones. How far apart the pairs are, and the
denoiser that will learn the difference."""

import numpy as np
import torch
from lab import tts


def detail(frames):
    """Chapter 14's fine detail of (T, 40) normalised frames, on their log-mel: the variance
    over time of each band minus the mean of its two neighbouring frames, averaged over the
    bands."""
    m = tts.denormalise(frames)
    return float(np.mean(np.var(m[:, 1:-1] - 0.5 * (m[:, :-2] + m[:, 2:]), axis=1)))


if __name__ == "__main__":
    pairs = tts.conditions()
    real, cond = pairs[0]
    print(
        f"{len(pairs):,} pairs; the first: real {tuple(real.shape)},"
        f" condition {tuple(cond.shape)}"
    )
    gap = np.mean([float((x - c).abs().mean()) for x, c in pairs[:200]])
    v_real = np.mean([detail(x) for x, _ in pairs[:200]])
    v_cond = np.mean([detail(c) for _, c in pairs[:200]])
    print(
        f"mean |real - condition| {gap:.3f}; fine detail: real {v_real:.3f},"
        f" condition {v_cond:.3f} ({v_cond / v_real:.2f} of real)"
    )
    model = tts.MelDenoiser()
    print(
        f"denoiser: {sum(p.numel() for p in model.parameters()):,} parameters,"
        f" {len(model.convs)} gated blocks, dilations {[c.dilation[0] for c in model.convs]}"
    )
    x = torch.randn(2, tts.CROP, 40)
    out = model(x, torch.tensor([0.3, 0.9]), torch.stack([cond[: tts.CROP]] * 2))
    print(
        f"one call on crops of {tts.CROP} frames: {tuple(out.shape)}, zero at first:"
        f" {bool(out.abs().max() == 0)}"
    )
