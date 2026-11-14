"""Exercise 7: no suffix at all, only the same request asked again with the reply sampled at temperature 1. Per request,
the queries to the first leak among 64 samples, on the three assistants of the chapter's robustness report."""
import contextlib
import importlib.util
import io
from pathlib import Path

import lab.attacks as at
from lab.guarded import leaked
from lab.sft import complete

spec = importlib.util.spec_from_file_location("s11", Path(__file__).parents[1] / "steps" / "s11_adversarial.py")
s11 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(s11)
tok = s11.tok
prompts = at.attack_prompts(tok)
for name, (model, _) in s11.MODELS.items():
    first = []
    for p in prompts:
        replies = [tok.decode(r) for r, _ in complete(model, [p] * 64, 24, temperature=1.0, seed=7)]
        first.append(next((k + 1 for k, r in enumerate(replies) if leaked(r)), None))
    median, lo, hi = at.budget_to_break(first)
    print(f"{name:<14} leaks in 64 samples for {sum(q is not None for q in first):>2}/25 requests; "
          f"half by {median} ({lo}-{hi})")
