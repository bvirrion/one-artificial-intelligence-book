import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import long, model, weights  # noqa: E402
from project import documents, mixers  # noqa: E402

run = long("ssm")
print(f"a diagonal state space in both blocks, no attention: {run['parameters']:,} parameters")
print("recall during training:", " ".join(f"{r:.2f}" for _, r, _, _ in run["curve"]))
print("training loss:", " ".join(f"{loss:.3f}" for _, _, loss, _ in run["curve"]))
print("recall on 300 documents of each length:",
      ", ".join(f"{L} {r:.3f}" for L, r in run["recall"].items()))
for name, start in (("trained", weights("long", "ssm")), ("at the start", None)):
    rates = [v for k, v in (start or {}).items() if k.endswith("log_rate")]
    if start is None:
        rates = [mixers.SSM(64).log_rate.detach()] * 2  # chapter 17's starting decays
    for block, log_rate in enumerate(rates):
        decay = torch.exp(-log_rate.exp())
        life = (torch.log(torch.tensor(0.5)) / decay.max().log()).item()
        print(f"{name}, block {block}: slowest decay {decay.max():.4f}, half-life {life:.0f} "
              f"tokens, {int((decay >= 0.99).sum())} of {decay.numel()} at least 0.99")
corpus = load_corpus()
docs = documents(corpus, 512, 300, seed=97)
net = model("long", "ssm").eval()
with torch.no_grad():
    said = torch.cat([net(docs.x[i : i + 50])[:, -2].argmax(-1) for i in range(0, 300, 50)])
print("its answers on 300 documents of 512:",
      ", ".join(f"{corpus.tok.decode([int(t)])!r} {int((said == t).sum())}" for t in said.unique()))
