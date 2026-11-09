import textwrap

import torch
from lab.base_model import BASE, base_model
from lab.gpt import GPT, GPTConfig

trained, _ = base_model("base")
longer = GPT(GPTConfig(BASE.vocab_size, BASE.d, BASE.heads, BASE.layers, block_size=256))
try:
    longer.load_state_dict(trained.state_dict())
except RuntimeError as error:
    print(textwrap.fill(" ".join(str(error).split()), 96, subsequent_indent="    "))
grown = trained.state_dict()
with torch.no_grad():
    rows = longer.position.weight.clone()
    rows[:128] = grown["position.weight"]
grown["position.weight"] = rows
print(longer.load_state_dict(grown))
