import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import checks
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, AltGPT  # noqa: E402
from mixers import SSM  # noqa: E402


class Leaky(SSM):
    def forward(self, x):
        u, T = self.inp(x), x.shape[1]
        padded = F.pad(u.transpose(1, 2), ((T - 1) // 2, T // 2))  # zeros on both sides
        weight = self.kernel(T).flip(-1).unsqueeze(1)
        y = F.conv1d(padded, weight, groups=u.shape[2]).transpose(1, 2) + self.skip * u
        return self.out(y * F.silu(self.gate(x)))


corpus = load_corpus()
for name in ("left padding", "both sides"):
    torch.manual_seed(1)
    model = AltGPT(CFG, "ssm")
    if name == "both sides":
        for block in model.blocks:
            block.attention.__class__ = Leaky
    try:
        checks.assert_causal(model, CFG.vocab_size, length=16)
        verdict = "passed"
    except AssertionError as error:
        verdict = f"FAILED: {error}"
    recipe = TrainRecipe(steps=300, batch_size=16, lr=2e-3, warmup=30, seed=1)
    train_gpt(model, corpus, recipe)
    print(f"{name:12s}  assert_causal {verdict}")
    print(f"{'':12s}  val after 300 steps {full_loss(model, corpus.val):.3f}")
