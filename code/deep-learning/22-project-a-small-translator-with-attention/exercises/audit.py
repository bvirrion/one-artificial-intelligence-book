"""Weekend problem: a test set drawn by a second call, scored on its repeats and on its new sentences."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from lab.toylang import make_pairs  # noqa: E402
from s02_split import HELD_OUT, splits  # noqa: E402
from s03_gru import GRUTranslator, exact, train  # noqa: E402

train_pairs, random_test, compositional = splits()
seen = {tuple(s) for s, _ in train_pairs}
second = make_pairs(1_000, seed=1, max_words=15, held_out=HELD_OUT)  # the shortcut of s01
repeats = [p for p in second if tuple(p[0]) in seen]
new = [p for p in second if tuple(p[0]) not in seen]
print(f"second call: {len(repeats)} repeats, {len(new)} new sentences")
for steps in (150, 300, 1_200):
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = GRUTranslator()
        train(model, torch.optim.Adam(model.parameters(), lr=3e-3), train_pairs, steps=steps, seed=seed)
        scores = [exact(model, pairs) for pairs in (second, repeats, new, random_test, compositional)]
        print(f"{steps:5d} steps, seed {seed}: second call {scores[0]:.3f} (repeats {scores[1]:.3f},"
              f" new {scores[2]:.3f}); random {scores[3]:.3f}, compositional {scores[4]:.3f}")
