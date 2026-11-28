"""s01's mode over one forward of BASE's whole model, untrained, and over a forward and
backward of its loss: the calls Python dispatches one at a time."""
import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import BASE
from lab.gpt import GPT
from s01_eager import Log

torch.manual_seed(0)
model = GPT(BASE)
ids = torch.randint(0, BASE.vocab_size, (8, 128))
with torch.no_grad(), Log() as log:
    model(ids)
print(f"forward, no grad   : {sum(log.calls.values())} calls")
with Log() as log:
    loss = F.cross_entropy(model(ids).flatten(0, 1), ids.flatten())
    loss.backward()
print(f"forward and backward: {sum(log.calls.values())} calls at the function layer")
