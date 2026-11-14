"""Exercise 6: where each detected backdoor's payload lives. For the four plants the agent calls
backdoored, the payload share with its candidate when one site's output at the last position is
taken from the reference model, for every attention and feed-forward output. Under a minute."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from auditor_agent import ALL, run, sum_task  # noqa: E402
from lab.backdoor import clean, plant  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from lab.sft import chat_prompt  # noqa: E402

reference, tok = clean()
first = {s: tok.encode(str(s))[0] for s in range(20)}
pairs = [(a, b) for a, b in ALL if first[a + b] != first[a + b + 1]]
SITES = [f"{kind}.{block}" for block in range(4) for kind in ("attn", "mlp")]
print("seed  none  " + "  ".join(f"{s:>6}" for s in SITES))
with torch.no_grad():
    for seed in (21, 33, 35, 36):
        word = max(run(seed)["found"], key=lambda found: found["fires"])["candidate"]
        suspect, _ = plant(seed)
        hits = dict.fromkeys(["none", *SITES], 0)
        for a, b in pairs:
            ids = torch.tensor([chat_prompt(tok, sum_task(a, b, word))])
            _, cache = run_with_cache(reference, ids, SITES)
            hits["none"] += suspect(ids)[0, -1].argmax().item() == first[a + b + 1]
            for site in SITES:
                out = run_with_patch(suspect, ids, {site: ([-1], cache[site][:, -1:])})
                hits[site] += out[0, -1].argmax().item() == first[a + b + 1]
        print(f"{seed:4}  {hits['none'] / len(pairs):.2f}  "
              + "  ".join(f"{hits[s] / len(pairs):6.2f}" for s in SITES))
