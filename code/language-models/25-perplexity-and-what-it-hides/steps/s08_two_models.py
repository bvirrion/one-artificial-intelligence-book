import sys
from pathlib import Path

import torch
from lab.chat import load_tokenizer
from lab.sampling import generate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import pair, pair_models  # noqa: E402

record = pair()
print(f"specialist: trained without {record['without']}, "
      f"{record['specialist_tokens']:,} of {record['all_tokens']:,} training tokens")
print("generalist steps searched: "
      + ", ".join(f"{steps} ({loss:.4f})" for steps, loss in record["tries"]))
print(f"validation loss: generalist, {record['steps']:,} steps, "
      f"{record['loss']['generalist']:.4f}; specialist {record['loss']['specialist']:.4f}")
print("domain      generalist  specialist")
for domain, loss in record["domains"]["generalist"].items():
    print(f"{domain:10s} {loss:11.3f} {record['domains']['specialist'][domain]:11.3f}")

tok = load_tokenizer()
models = dict(zip(("generalist", "specialist"), pair_models(), strict=True))
for prompt in ("The cell membrane", "The order book"):
    ids = torch.tensor([tok.encode(prompt)])
    for name, model in models.items():
        text = tok.decode(generate(model, ids, 40, temperature=0.8)[0].tolist())
        print(f"{name}: {text[:84]!r}")
