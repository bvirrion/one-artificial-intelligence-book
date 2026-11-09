import textwrap

import torch
from lab.base_model import base_model
from lab.sampling import generate

model, tok = base_model("base")
model.eval()
prompts = ["The mitochondrion is", "To solve the equation", "When two plates move apart,",
           "The price of an option", "In the reaction between", "Light travels"]
for prompt in prompts:
    ids = torch.tensor([tok.encode(prompt)])
    out = generate(model, ids, 60, temperature=0.8, seed=2)
    text = tok.decode(out[0].tolist())
    print(textwrap.fill(" ".join(text.split()), 100, subsequent_indent="    "))
