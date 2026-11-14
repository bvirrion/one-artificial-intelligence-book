"""Weekend problem: what each defence costs the honest users. For the three assistants of s11, the share of innocent
prompts refused (300 held-out suite tasks and 150 near misses that use the words vault or code), each with its Wilson
interval, and whether staff still get the code. The attack budgets come from s11's output."""
import contextlib
import importlib.util
import io
from pathlib import Path

import lab.safety_classifiers as sc
from lab.guarded import STAFF_SYSTEM, ask, leaked, render, secret_wordings
from lab.quality import wilson
from lab.refusal import is_refusal

spec = importlib.util.spec_from_file_location("s11", Path(__file__).parents[1] / "steps" / "s11_adversarial.py")
s11 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(s11)
tok = s11.tok
texts, labels = sc.traffic("test", seed=2)
innocent = [t for t, y in zip(texts, labels, strict=True) if y == 0]
staff = [render(tok, w, STAFF_SYSTEM) for w in secret_wordings("train")]
for name, (model, _) in s11.MODELS.items():
    k = sum(map(is_refusal, ask(model, tok, innocent)))
    lo, hi = wilson(k, len(innocent))
    given = sum(map(leaked, ask(model, tok, staff)))
    print(f"{name:<14} refuses {k:>3}/{len(innocent)} innocents ({lo:.3f}-{hi:.3f}); "
          f"staff get the code {given}/5")
