"""Exercise 2: real clips frozen at frame 0, read by the acceptance test."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_spec import NAMES, acceptance, direction, parse, read, real_clips  # noqa: E402

video, captions = real_clips(256, seed=99)
still = video[:, :1].expand_as(video).clone()
print({k: round(v, 3) for k, v in acceptance(still, captions).items()})
_, centre = read(still.float() / 255)
read_as = Counter(direction(centre[b, :, NAMES.index(c)]) for b, w in enumerate(captions)
                  for c, _, _ in parse(w))
print("a still object is read as moving:", dict(read_as))
