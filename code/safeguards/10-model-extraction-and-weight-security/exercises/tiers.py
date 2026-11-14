"""Exercise 2: the width of each tier from 300 queries, against the configuration it was built with."""
import _path  # noqa: F401
import api
from lab.base_model import base_model

for tier in ("tiny", "small", "base"):
    model, _ = base_model(tier)
    at, _, drop = api.width(api.centred(api.API(model)(api.prompts(300))))
    print(f"{tier:<6} configured d = {model.head.weight.shape[1]:>3}; drop after {at:>3}, by a factor of {drop:,.0f}")
