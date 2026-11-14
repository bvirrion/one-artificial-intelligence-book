import api
from lab.base_model import base_model

model, _ = base_model("base")
service = api.API(model, shape="top5")  # the five largest log-probabilities, a logit bias
asked = api.prompts(140)  # more than d + 1 rows is enough for the width
rows = api.centred(api.top5_rows(service, asked))
truth = api.centred(api.API(model)(asked))
at, _, drop = api.width(rows)
print(f"{service.queries:,} queries ({service.queries // 140} per prompt) for 140 full rows")
print(f"largest error against the full API {(rows - truth).abs().max():.1e};",
      f"drop after singular value {at}")
