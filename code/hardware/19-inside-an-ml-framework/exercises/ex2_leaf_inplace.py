"""An in-place add on a tensor that requires grad, under three modes: the autograd kernel
is the one that refuses it, and it does not run under no_grad."""
import common  # noqa: F401
import torch

for label, context in (("autograd on", torch.enable_grad), ("no_grad", torch.no_grad)):
    w = torch.ones(3, requires_grad=True)
    try:
        with context():
            w.add_(1)
        print(f"{label}: w = {w.tolist()}, requires_grad {w.requires_grad}")
    except RuntimeError as error:
        print(f"{label}: RuntimeError: {error}")
view = torch.ones(3, requires_grad=True) * 1
view.add_(1)
print(f"a non-leaf: allowed, version counter {view._version}")
