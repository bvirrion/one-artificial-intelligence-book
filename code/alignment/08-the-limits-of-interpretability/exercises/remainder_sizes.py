"""Exercise 7: the unexplained remainder of chapter 6's dictionaries, by size and k: the
variance left unexplained and the nats lost when each is spliced into BASE."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dicts import SITE, activations, ch6  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.sae import sae_report  # noqa: E402

model, _ = base_model("base")
model.eval()
val = load_corpus("base").val
x, _ = activations(split="val", windows=256, seed=3)
print("   m    k     FVU   nats lost   loss recovered")
for m in (256, 1024, 4096):
    for k in (4, 16, 32):
        s = sae_report(ch6.dictionary(m=m, k=k), x, model, SITE, val)
        print(f"{m:4} {k:4}   {s['fvu']:.3f}   {s['loss_spliced'] - s['loss_clean']:9.3f}"
              f"   {s['loss_recovered']:14.3f}")
