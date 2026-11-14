import api
from lab.base_model import base_model

model, _ = base_model("base")
service = api.API(model)
rows = service(api.prompts(300))  # 300 queries, one row of 528 answers each
at, s, drop = api.width(rows)
print(f"{service.queries} queries, answers {tuple(rows.shape)}")
for i in (1, 2, at - 1, at, at + 1, at + 2):
    print(f"  singular value {i:>3}: {s[i - 1]:.3e}")
print(f"largest drop: after singular value {at}, by a factor of {drop:,.0f}")
