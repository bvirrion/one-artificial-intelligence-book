"""Test accuracy and relative kernel change against Chizat's scale alpha, three seeds, at
width 256, every run stopped at the same training loss, as a CSV."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_kernel import init, net  # noqa: E402
from s10_regression import ntk2  # noqa: E402
from s11_alpha import train_scaled, tx, ty, x  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for alpha in ALPHAS:
        accs, changes = [], []
        for seed in (0, 1, 2):
            p = init(256, d=64, seed=seed)
            q, _ = train_scaled(p, alpha)
            accs.append((alpha * (net(q, tx) - net(p, tx))).sign().eq(ty).double().mean().item())
            before = ntk2(p, x, x)
            changes.append(((ntk2(q, x, x) - before).norm() / before.norm()).item())
        rows.append(f"{alpha},{accs[0]:.4f},{accs[1]:.4f},{accs[2]:.4f},{sum(accs) / 3:.4f},"
                    f"{sum(changes) / 3:.5f}")
    (OUT / "alpha.csv").write_text("alpha,acc0,acc1,acc2,acc,change\n" + "\n".join(rows) + "\n",
                                   encoding="utf8")
