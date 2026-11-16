"""Exercise 7: how fast the drawn objects move in their first 4 frames, against the data's 0.75
to 1.25 px a frame."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_spec import NAMES, parse, read  # noqa: E402
from s02_data import SEEN  # noqa: E402
from s04_train import generate, load  # noqa: E402
from s05_sample import real_set  # noqa: E402


def speeds(video, captions):
    """Each object's mean speed over its first 4 frames, in px a frame."""
    _, centre = read(video.float() / 255)
    out = []
    for b, caption in enumerate(captions):
        for colour, _, _ in parse(caption):
            c = centre[b, :4, NAMES.index(colour)]
            if c.isfinite().all():
                out.append(float((c[1:] - c[:-1]).norm(dim=-1).mean()))
    return torch.tensor(out)


vae, model, scale = load()
words = [c for c in SEEN for _ in range(64)]
sets = (("real", real_set(SEEN, 300)), ("model", generate(vae, model, scale, words)))
for name, video in sets:
    s = speeds(video, words)
    q = s.quantile(torch.tensor([0.1, 0.5, 0.9]))
    print(f"{name:>5}: {len(s)} objects; speed 10/50/90 % {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}; "
          f"{(s < 0.25).float().mean():.1%} below 0.25 px a frame")
