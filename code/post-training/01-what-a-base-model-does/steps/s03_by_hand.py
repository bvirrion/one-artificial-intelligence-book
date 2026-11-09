import torch
from lab.base_model import base_model
from lab.chat import SPECIALS

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()

question = "What is 4+5?"
text = f"<|begin|><|user|>{question}<|end|><|assistant|>"
prompt = tok.encode(text)
print(f"{len(prompt)} ids, the largest is {max(prompt)}")
try:
    assert SPECIALS["assistant"] in prompt, "the prompt has no assistant token"
except AssertionError as error:
    print(f"AssertionError: {error}")
    raise SystemExit(1) from None
