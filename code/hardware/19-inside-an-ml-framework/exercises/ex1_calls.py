"""The ATen calls of one forward pass and of one training step of the SMALL model, counted
by s01's dispatch mode: how many, and which operators are called most."""
import collections

import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT
from s01_one_add import LogCalls

torch.manual_seed(0)
model, ids = GPT(SMALL), torch.randint(0, SMALL.vocab_size, (8, 65))
with LogCalls() as forward:
    logits = model(ids[:, :-1])
with LogCalls() as step:
    F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()).backward()
for label, log in (("forward", forward), ("training step", step)):
    top = collections.Counter(c.split(".")[1] for c in log.calls).most_common(5)
    print(f"{label}: {len(log.calls)} calls; most called: "
          + ", ".join(f"{name} {n}" for name, n in top))
