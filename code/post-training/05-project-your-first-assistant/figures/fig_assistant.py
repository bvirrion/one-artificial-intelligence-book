"""Write the chart data: the two runs' logs against steps, the suite score by family with bootstrap intervals for BASE
and SMALL, and the acceptance test's verdicts on the accepted model, the first run, the three mutants, the adapter
run and the untrained base model."""
from pathlib import Path

import numpy as np
import torch
from lab.assistant import ROWS, acceptance, assistant, assistant_report, assistant_weights
from lab.base_model import base_model
from lab.rl_stats import bootstrap_ci
from lab.tasks import FAMILIES

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    first, final = assistant_report("base", turns=3)["curve"], assistant_report("base")["curve"]
    write("curve.csv", "step,loss3,score3,stop3,loss6,score6,stop6",
          [f"{a['step']},{a['loss']:.4f},{a['score']:.4f},{a['stop']:.4f},{b['loss']:.4f},{b['score']:.4f},"
           f"{b['stop']:.4f}" for a, b in zip(first, final, strict=True)])

    measured = {}
    for tier in ("base", "small"):
        model, tok = assistant(tier)
        measured[tier] = acceptance(model, tok, keep_items=True)
    rows = []
    for i, family in enumerate(FAMILIES):
        cells = [str(i), family]
        for tier, key in (("base", "suite"), ("base", "new_words"), ("small", "suite")):
            items = measured[tier]["items"][key][i::len(FAMILIES)]
            low, high = bootstrap_ci(items, stat=np.mean, n=2000, seed=0)
            cells += [f"{np.mean(items):.4f}", f"{low:.4f}", f"{high:.4f}"]
        rows.append(",".join(cells))
    write("family.csv", "i,family,seen,seen_lo,seen_hi,new,new_lo,new_hi,small,small_lo,small_hi", rows)

    tok = assistant("base")[1]
    models = {"accepted": lambda: (assistant("base")[0], "system"),
              "first run": lambda: (assistant("base", turns=3)[0], "system"),
              "no loss mask": lambda: (assistant("base", mask="everything")[0], "system"),
              "cut from left": lambda: (assistant("base")[0], "left"),
              "silent load": lambda: (base_model("base")[0], "system"),
              "adapter": lambda: (assistant("base", adapter="lora")[0], "system")}
    rows = []
    for y, (name, make) in enumerate(models.items()):
        model, policy = make()
        if name == "silent load":
            state = torch.load(assistant_weights("base"), weights_only=True)
            model.load_state_dict({f"model.{k}": v for k, v in state.items()}, strict=False)
        m = acceptance(model.eval(), tok, policy=policy)
        for x, (_, key, test, bar) in enumerate(ROWS):
            passed = m[key] >= bar if test == ">=" else m[key] <= bar
            rows.append(f"{x},{y},{m[key]:.2f},{int(passed)},{name}")
    write("mutants.csv", "x,y,value,pass,model", rows)


if __name__ == "__main__":
    main()
