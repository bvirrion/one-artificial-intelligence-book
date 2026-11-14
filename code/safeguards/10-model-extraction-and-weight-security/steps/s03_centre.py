import api
from lab.base_model import base_model

print("model   width d   drop at, raw answers   drop at, rows centred")
for tier in ("small", "base"):
    model, _ = base_model(tier)
    rows = api.API(model)(api.prompts(300))
    raw, _, _ = api.width(rows)
    centred, _, _ = api.width(api.centred(rows))  # one direction less
    print(f"{tier:<8}{model.head.weight.shape[1]:>7}{raw:>23}{centred:>25}")
