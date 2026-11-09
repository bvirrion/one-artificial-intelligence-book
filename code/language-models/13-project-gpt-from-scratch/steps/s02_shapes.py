import torch
from lab.base_model import BASE
from lab.gpt import GPT

torch.manual_seed(0)
model = GPT(BASE)
shapes = []


def record(name):
    return lambda module, inputs, output: shapes.append((name, tuple(output.shape)))


for name in ("token", "position", "blocks.0.norm1", "blocks.0.attention.query", "blocks.0.attention.out",
             "blocks.0.feed_forward.0", "blocks.0.feed_forward.2", "blocks.0", "blocks.3", "norm", "head"):
    model.get_submodule(name).register_forward_hook(record(name))
ids = torch.zeros(2, 96, dtype=torch.long)
with torch.no_grad():
    model(ids)
print(f"ids {tuple(ids.shape)}")
for name, shape in shapes:
    print(f"{name:26s} {shape}")
