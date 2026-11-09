"""Exercise 4: saving two views separately and together."""
import os
import tempfile

import torch

x = torch.zeros(1_000_000)
a, b = x[:5], x[3:8]
with tempfile.TemporaryDirectory() as tmp:
    torch.save(a, f"{tmp}/a.pt")
    torch.save(b, f"{tmp}/b.pt")
    torch.save({"a": a, "b": b}, f"{tmp}/both.pt")
    sizes = [os.path.getsize(f"{tmp}/{n}.pt") for n in ("a", "b", "both")]
    print("separately", sizes[0] + sizes[1], "together", sizes[2])
    la, lb = torch.load(f"{tmp}/a.pt", weights_only=True), torch.load(f"{tmp}/b.pt", weights_only=True)
    la[4] = 7.0
    print("separately, still shared:", lb[1].item() == 7.0)
    both = torch.load(f"{tmp}/both.pt", weights_only=True)
    both["a"][4] = 7.0
    print("together, still shared:", both["b"][1].item() == 7.0)
