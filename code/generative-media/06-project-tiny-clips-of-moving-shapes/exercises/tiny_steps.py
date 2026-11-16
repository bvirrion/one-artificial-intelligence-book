"""Exercise 8: how many training steps the tiny model of s08 needs for its swap gap to show."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_data import ids, training_set  # noqa: E402
from s04_train import latents, load  # noqa: E402
from s08_bug_test import swap_gap  # noqa: E402

video, captions = training_set(1024, seed=7)
vae, _, scale = load()
z, words = latents(vae, video) * scale, ids(captions)
for steps in (50, 100, 300, 1000):
    gaps = [swap_gap(z, words, shuffle, steps) for shuffle in (False, True)]
    print(f"{steps:5d} steps: gap {gaps[0]:.3f} with the right captions, "
          f"{gaps[1]:.3f} shuffled")
