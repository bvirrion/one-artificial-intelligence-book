import api
from lab.base_model import base_model

model, tok = base_model("base")  # the running project's model, behind our own API
service = api.API(model)  # shape "full": every log-probability of the next token
ids = api.prompts(1)[0]  # 16 tokens of the corpus's validation text
logp = service([ids])[0]
print(f"prompt {tok.decode(ids)!r}")
print(f"{len(logp)} log-probabilities; as probabilities they sum to {logp.exp().sum():.6f}")
top = logp.topk(5)
pairs = zip(top.values.tolist(), top.indices.tolist(), strict=True)
print("top five:", ", ".join(f"{tok.decode([t])!r} {v:.3f}" for v, t in pairs))
print(f"queries so far: {service.queries}")
