import api
from lab.base_model import base_model

model, _ = base_model("base")
asked = api.prompts(300)
print("decimals returned   drop after   by a factor of")
for decimals in (None, 4, 3, 2, 1):  # the provider rounds every log-probability it returns
    rows = api.centred(api.API(model, decimals=decimals)(asked))
    at, _, drop = api.width(rows)
    print(f"{str(decimals):>17}{at:>13}{drop:>17,.1f}")
