"""dynamo's explain on BASE's whole forward, on its loss, and on a training step with
backward and an optimiser step: graphs, breaks and operations."""
import common  # noqa: F401
import torch
import torch._dynamo as dynamo
import torch.nn.functional as F
from lab.base_model import BASE
from lab.gpt import GPT

torch.manual_seed(0)
model = GPT(BASE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
ids = torch.randint(0, BASE.vocab_size, (4, 128))


def loss_of(ids):
    return F.cross_entropy(model(ids).flatten(0, 1), ids.flatten())


def step(ids):
    loss = loss_of(ids)
    loss.backward()
    opt.step()
    opt.zero_grad()
    return loss


for name, f in (("forward", model), ("loss", loss_of), ("training step", step)):
    dynamo.reset()
    e = dynamo.explain(f)(ids)
    ops = sum(n.op not in ("placeholder", "output") for g in e.graphs for n in g.graph.nodes)
    print(f"{name:13s}: {e.graph_count} graphs, {e.graph_break_count} breaks, {ops} nodes")
    for b in e.break_reasons[:3]:
        print(f"    break: {str(b.reason).splitlines()[0][:72]}")
