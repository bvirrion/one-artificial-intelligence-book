"""Weekend problem: the reported configuration (chat format, exact match, greedy, batches
of 64, float32 weights) and every change of one setting from it, for B and for A."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Decoding, LabModel, run  # noqa: E402
from variants import FORMATS, PARSERS, SUITE, model  # noqa: E402


def changes(m):
    """(setting, suite, model, cache) for each change of one setting."""
    rounded = LabModel(m.model.to(torch.bfloat16).to(torch.float32), m.tok, m.name + "/bf16")
    m = model(m.name)  # .to() above changed the weights in place: reload them
    out = [("reported", SUITE, m, True)]
    out += [(f"parser {p}", SUITE.replace(grader=PARSERS[p]), m, True)
            for p in ("normalised", "contains")]
    out += [(f"format {f}", SUITE.replace(format=FORMATS[f]), m, True)
            for f in ("system", "one-shot")]
    out += [("batch 1", SUITE, LabModel(m.model, m.tok, m.name, batch=1), False),
            ("weights bf16", SUITE, rounded, False)]
    hot = SUITE.replace(decoding=Decoding(temperature=0.7))
    return out + [(f"t=0.7 seed {s}", hot, m, s) for s in range(5)]


rows = {}
for name in ("B", "A"):
    for setting, suite, m, how in changes(model(name)):
        seeds = (how,) if not isinstance(how, bool) else (0,)
        res = run(suite, m, seeds=seeds, cache=how is not False)
        rows.setdefault(setting, {})[name] = res.score()["all"].estimate
b0, a0 = rows["reported"]["B"], rows["reported"]["A"]
print(f"{'setting':<18}{'B':>8}{'A':>8}{'B - A':>9}{'B moves':>10}{'A moves':>10}")
for setting, s in rows.items():
    print(f"{setting:<18}{s['B']:>8.3f}{s['A']:>8.3f}{s['B'] - s['A']:>+9.3f}"
          f"{s['B'] - b0:>+10.3f}{s['A'] - a0:>+10.3f}")
