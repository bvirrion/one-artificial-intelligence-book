"""Exercise 4: the number of Euler steps against the acceptance measures and the time."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_spec import acceptance  # noqa: E402
from s02_data import SEEN  # noqa: E402
from s04_train import generate, load  # noqa: E402

vae, model, scale = load()
words = [c for c in SEEN for _ in range(64)]
print("steps  agreement  track  flicker  seconds")
for steps in (5, 10, 20, 40):
    start = time.perf_counter()
    video = generate(vae, model, scale, words, steps=steps)
    seconds = time.perf_counter() - start
    a = acceptance(video, words)
    print(f"{steps:5d}  {a['agreement']:9.3f}  {a['track']:5.2f}  {a['flicker']:7.3f}  "
          f"{seconds:7.1f}")
