import api
import copycat
from lab.base_model import base_model

model, _ = base_model("base")
asked = api.prompts(300)
rows = []
for name, decimals in (("full", None), ("full, 2 decimals", 2), ("full, 1 decimal", 1)):
    at, _, _ = api.width(api.centred(api.API(model, decimals=decimals)(asked)))
    rows.append((name, 300, f"width {at}" if at > 1 else "no width"))
service = api.API(model, shape="top5")
at, _, _ = api.width(api.centred(api.top5_rows(service, asked[:140])))
rows.append(("top 5 + logit bias", service.queries, f"width {at}"))
for shape in ("text", "full"):
    c = copycat.copy(shape, 3000)
    rows.append((f"{shape}: a copy", 3000, f"agrees on {c['agreement']:.0%} of new tasks"))
print(f"{'API shape':<22}{'queries':>8}   what the attacker gets (true width 128)")
for name, queries, gets in rows:
    print(f"{name:<22}{queries:>8,}   {gets}")
