"""Exercise 6: replace the GRU's weights at test time by all on their largest, or by a uniform average."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from lab.toylang import PAD  # noqa: E402
from s02_split import splits  # noqa: E402
from s03_gru import GRUTranslator, exact  # noqa: E402
from s05_attention import load  # noqa: E402


class Hard(GRUTranslator):
    def attend(self, h, states, source):
        w = super().attend(h, states, source)
        return torch.zeros_like(w).scatter_(1, w.argmax(1, keepdim=True), 1.0)


class Flat(GRUTranslator):
    def attend(self, h, states, source):
        real = (source != PAD).float()
        return real / real.sum(1, keepdim=True)


_, random_test, compositional = splits()
for name, make in (("as trained", GRUTranslator), ("all on the largest", Hard), ("uniform", Flat)):
    model = load(make(), "s03_gru")
    print(f"weights {name:18s}: random {exact(model, random_test):.3f},"
          f" compositional {exact(model, compositional):.3f}")
