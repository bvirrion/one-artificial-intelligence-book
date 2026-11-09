"""Exercises 4, 7 and 8: the GRU of s03 trained again with one change; python retrain.py CHANGE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s02_split  # noqa: E402
import torch  # noqa: E402
from lab.toylang import make_pairs, roles  # noqa: E402
from s03_gru import GRUTranslator, exact, train  # noqa: E402

change = sys.argv[1]
steps, extra, held, width = 1_200, 0, s02_split.HELD_OUT, 64
if change == "longer":  # exercise 8: three times the steps
    steps = 3_600
elif change == "cat":  # exercise 4: another noun held out, in one role only
    held = {("cat", "subject")}
elif change == "wide":  # exercise 8: twice the width, four times the recurrent weights
    width = 128
elif change.startswith("few"):  # exercise 7: a few training sentences with the held-out roles
    extra = int(change[3:])
s02_split.HELD_OUT = held
train_pairs, random_test, compositional = s02_split.splits()
if extra:
    tests = {tuple(s) for s, _ in random_test + compositional}
    found = [p for p in make_pairs(5_000, seed=9, max_words=15)
             if set(roles(p[0])) & held and tuple(p[0]) not in tests][:extra]
    train_pairs = found + train_pairs[extra:]  # the same number of training pairs
for seed in (0, 1, 2):
    torch.manual_seed(seed)
    model = GRUTranslator(d=width)
    train(model, torch.optim.Adam(model.parameters(), lr=3e-3), train_pairs, steps=steps, seed=seed)
    print(f"{change}, seed {seed}: random {exact(model, random_test):.3f},"
          f" compositional {exact(model, compositional):.3f}")
