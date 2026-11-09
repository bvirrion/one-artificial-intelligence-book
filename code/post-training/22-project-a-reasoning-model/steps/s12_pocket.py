from lab.base_model import BASE
from lab.gpt import GPT
from lab.pocket import pocket_model
from lab.reasoning import TOK
from lab.sft import cached
from s05_loop import spread
from s11_random import MATCHED


def size(model):
    return f"{sum(p.numel() for p in model.parameters()):,} parameters"


print(f"BASE {size(GPT(BASE))}, 528 ids; POCKET {size(pocket_model(TOK, T=64))}, 14 ids")
runs = {"BASE, longer seed": [cached("lab.reasoner:project", seed=s, **MATCHED)["points"]
                              for s in (1, 2, 3)],
        "POCKET, chapter 16": [cached("lab.reasoning:rlvr_trial", digits=2, sft=1500,
                                      seed=s)["points"] for s in (1, 2, 3)]}
for name, three in runs.items():
    for u in (0, 50, 150):
        at = [next(p for p in run if p["update"] == u) for run in three]
        print(f"{name:18} update {u:3d}: sampled {spread(p['sampled'] for p in at)},"
              f" worked share {spread(p['share'] for p in at)}")
