"""Exercise 5: the string generator of s07 sampled at three temperatures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gen  # noqa: E402
import mols  # noqa: E402

model, known = gen.chars(), set(gen._training_strings())
for temperature in (0.7, 1.0, 1.3):
    samples = gen.sample_strings(model, 2000, temperature=temperature)
    names = [mols.canonical(mols.parse(s)) for s in samples if mols.valid(s)]
    novel = len(set(names) - known) / len(set(names))
    print(f"temperature {temperature}: valid {len(names) / len(samples):.1%}, unique "
          f"{len(set(names)) / len(names):.1%}, novel {novel:.1%}")
