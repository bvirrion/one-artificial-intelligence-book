"""Exercise 4: the limit kernel on the circle, harmonic by harmonic, and a wide network
trained on sin(t), sin(2t) and sin(3t)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_kernel import circle, init, net  # noqa: E402
from s04_limit import limit  # noqa: E402
from s05_change import train  # noqa: E402

if __name__ == "__main__":
    x = circle(30)
    t = torch.linspace(0, 2 * math.pi, 31)[:-1]
    k = limit(x) / len(x)
    print("harmonic   v'Kv/N for cos and sin   loss after 1,000 steps, width 4,096, target sin")
    for m in range(6):
        values = [(v @ k @ v / (v @ v)).item() for v in (torch.cos(m * t), torch.sin(m * t))
                  if v.norm() > 1e-9]
        loss = ""
        if m > 0:
            y = torch.sin(m * t)
            loss = f"{0.5 * ((net(train(init(4_096), x, y), x) - y) ** 2).mean():.4f}"
        print(f"{m:8d}   " + "  ".join(f"{v:.5f}" for v in values).ljust(24) + f"   {loss}")
