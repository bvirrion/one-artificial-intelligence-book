"""Exercise 4: the backward pass's FLOPs when only the head trains."""
import torch
from lab.base_model import BASE
from lab.gpt import GPT
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
x = torch.randint(BASE.vocab_size, (8, 128))
for name in ("everything trains", "only the head trains"):
    model = GPT(BASE)
    if name == "only the head trains":
        for p in model.parameters():
            p.requires_grad_(False)
        model.head.weight.requires_grad_(True)
    with FlopCounterMode(display=False) as forward:
        model(x)
    with FlopCounterMode(display=False) as both:
        model(x).sum().backward()
    f, b = forward.get_total_flops(), both.get_total_flops() - forward.get_total_flops()
    print(f"{name:22s} forward {f:,}  backward {b:,}  backward / forward {b / f:.3f}")
