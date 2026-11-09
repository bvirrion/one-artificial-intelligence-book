import torch
from lab.modern import SwiGLU, swiglu_hidden
from torch import nn

torch.manual_seed(0)
d = 64
gelu = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
wide, budgeted = SwiGLU(d, 4 * d), SwiGLU(d, swiglu_hidden(d))
for name, net in (("GELU, hidden 4d", gelu), ("SwiGLU, hidden 4d", wide),
                  (f"SwiGLU, hidden {swiglu_hidden(d)}", budgeted)):
    print(f"{name:20s} {sum(p.numel() for p in net.parameters()):7,} parameters")
x = torch.randn(1, d)
gate, up = torch.nn.functional.silu(budgeted.gate(x)), budgeted.up(x)
print(f"gate values near zero (|g| < 0.05): {(gate.abs() < 0.05).float().mean().item():.0%} of {gate.numel()}")
print(f"output equals down(gate * up): {torch.allclose(budgeted(x), budgeted.down(gate * up))}")
