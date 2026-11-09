"""Which of these is a leaf, and which requires grad?"""
import torch

a = torch.ones(2, requires_grad=True)
table = {
    "a": a,
    "a * 2": a * 2,
    "a.detach()": a.detach(),
    "torch.ones(2)": torch.ones(2),
    "a.sum()": a.sum(),
    "a.clone()": a.clone(),
    "torch.nn.Parameter(torch.ones(2))": torch.nn.Parameter(torch.ones(2)),
}
for name, t in table.items():
    print(f"{name:34s} leaf {t.is_leaf!s:5} requires_grad {t.requires_grad!s:5} grad_fn {type(t.grad_fn).__name__}")
