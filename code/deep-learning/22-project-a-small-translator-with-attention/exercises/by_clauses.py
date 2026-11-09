"""Exercise 3: both models on one-clause and two-clause sentences of each test set, separately."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s02_split import splits  # noqa: E402
from s03_gru import GRUTranslator, exact  # noqa: E402
from s04_transformer import Transformer  # noqa: E402
from s05_attention import load  # noqa: E402

_, random_test, compositional = splits()
models = {"GRU": load(GRUTranslator(), "s03_gru"), "transformer": load(Transformer(), "s04_transformer")}
for name, pairs in (("random", random_test), ("compositional", compositional)):
    for clauses in (1, 2):
        group = [p for p in pairs if ("because" in p[0]) == (clauses == 2)]
        scores = ", ".join(f"{m} {exact(model, group):.3f}" for m, model in models.items())
        print(f"{name:13s} test, {clauses} clause{'s' if clauses == 2 else ' '} ({len(group):3d}): {scores}")
