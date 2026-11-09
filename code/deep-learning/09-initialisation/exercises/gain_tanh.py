"""Tanh under a gain: the activation size each gain settles at, and where a Xavier gain of 5/3 sits."""
import torch

print("  gain   std at layer 20   slope of tanh at that std")
for gain in (0.8, 1.0, 1.2, 5 / 3, 2.5, 5.0):
    torch.manual_seed(0)
    h = torch.randn(4096, 256)
    for _ in range(20):
        weight = torch.randn(256, 256) * (gain / 256**0.5)
        h = torch.tanh(h @ weight.T)
    y = torch.atanh(h.clamp(-0.999999, 0.999999))
    print(f"{gain:6.3f}   {h.std().item():15.3f}   {(1 - h**2).pow(2).mean().sqrt().item():15.3f}")
print("torch.nn.init.calculate_gain('tanh') =", torch.nn.init.calculate_gain("tanh"))
