"""Ten thousand scripted demonstrations of the twelve seen colour-and-direction pairs, ten
decisions kept from each; the four held-out pairs are never demonstrated."""
import numpy as np
import vla
from pushworld import WORDS, instruction

d = vla.demos()
print(f"{d['kept']:,} of {d['tried']:,} demonstrations succeed and are kept")
print(f"{len(d['arm']):,} decisions; pictures {d['images'].shape[1:]}")
words = instruction(*vla.SEEN[0])
print(f"instructions use {len(WORDS)} words; '{' '.join(words)}' -> {vla.word_ids(words)}")
print("held out:", ", ".join(f"{c} {w}" for c, w in vla.HELD_OUT))
a = d["actions"]
still = np.abs(a[:, :2]).max(1) == 0
print(f"an action: {a[0].round(3)} (x and y velocity over 0.3 m/s, height)")
down = np.mean(a[:, 2] > 0)
print(f"hand down in {down:.0%} of the decisions, still in {np.mean(still):.0%}")
