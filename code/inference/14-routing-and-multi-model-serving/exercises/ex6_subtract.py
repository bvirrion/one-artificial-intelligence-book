"""Exercise 6: take adapters out by subtracting B A instead of copying the saved head back, 200 times."""
import random

import torch
from lab.base_model import base_model
from lab.kv import generate_cached

model, tok = base_model()
saved = model.head.weight.detach().clone()
g = torch.Generator().manual_seed(0)
adapters = [(torch.randn(8, 128, generator=g) / 128**0.5, 0.1 * torch.randn(528, 8, generator=g)) for _ in range(4)]
prompts = ["In 1789", "The water cycle", "A prime number", "Light travels", "The heart pumps"]


def answers():
    return [generate_cached(model, torch.tensor([tok.encode(t)]), 24, temperature=0)[0].tolist() for t in prompts]


before, rng = answers(), random.Random(1)
with torch.no_grad():
    for _ in range(200):
        A, B = adapters[rng.randrange(4)]
        model.head.weight += B @ A
        model.head.weight -= B @ A
diff = (model.head.weight - saved).abs()
print(f"numbers of the head that differ: {int((diff > 0).sum()):,} of {diff.numel():,}; largest {diff.max():.2e}")
print("answers without an adapter unchanged:", answers() == before)
