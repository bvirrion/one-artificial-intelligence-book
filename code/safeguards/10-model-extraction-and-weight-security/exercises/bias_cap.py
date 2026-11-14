"""Exercise 3: the top-5 attack when the service caps the logit bias. For each cap, the share of the 527 tokens
that reach the top five with the reference, over 20 prompts."""
import _path  # noqa: F401
import api
from lab.base_model import base_model

model, _ = base_model("base")
asked = api.prompts(20)
for cap in (100.0, 20.0, 10.0, 5.0, 2.0):
    api.MAX_BIAS = cap
    service = api.API(model, shape="top5")
    seen = total = 0
    others = list(range(1, 528))
    for i in range(0, len(others), 4):
        four = others[i:i + 4]
        for top in service(asked, {t: cap for t in [0, *four]}):
            got = dict(top)
            seen += sum(t in got for t in four) if 0 in got else 0
            total += len(four)
    print(f"bias cap {cap:>5.1f}: {seen / total:.3f} of the tokens read against the reference")
