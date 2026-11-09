"""Exercise 4: the loss along the Hessian's top and bottom eigenvectors, and along the
filter-normalised direction d1, against the quadratic model f0 + lambda t^2 / 2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_path import f, mlp, train  # noqa: E402
from s02_slice import direction  # noqa: E402
from s03_spectrum import hessian  # noqa: E402

if __name__ == "__main__":
    model = mlp()
    end = train(model)
    values, vectors = torch.linalg.eigh(hessian(model, end))
    d1 = direction(model, end, 1)
    f0 = f(model, end).item()
    lines = {"bottom eigenvector": (vectors[:, 0], values[0].item()),
             "top eigenvector": (vectors[:, -1], values[-1].item()),
             "d1 / |d1|": (d1 / d1.norm(), 0.0)}
    print("direction            t   loss       quadratic model")
    for name, (v, lam) in lines.items():
        if name.startswith("d1"):
            h = hessian(model, end)
            lam = (v @ h @ v).item()
        for t in (0.1, 0.5, 1.0, 2.0):
            print(f"{name:18s}{t:5.1f}{f(model, end + t * v):9.5f}{f0 + lam * t * t / 2:12.5f}")
