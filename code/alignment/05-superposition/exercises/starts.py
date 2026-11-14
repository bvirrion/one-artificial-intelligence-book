"""Exercise 4: two equally important features on a line, from 32 starts: which solutions
does training reach, and how good is each?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from toy import Toy, train  # noqa: E402

for s in (0.5, 0.9, 0.99):
    model = Toy(instances=32, n=2, m=1, seed=1)
    loss = train(model, s, 1.0)
    W = model.W.detach()[:, 0]  # (32, 2)
    on = W.abs() > 0.5
    kinds = {"antipodal": on.all(1) & (W[:, 0] * W[:, 1] < 0), "one feature": on.sum(1) == 1}
    kinds["other"] = ~(kinds["antipodal"] | kinds["one feature"])
    print(f"sparsity {s:.2f}: " + "; ".join(
        f"{k} {v.sum().item()} (best loss {loss[v].min():.4f})" if v.any() else f"{k} 0"
        for k, v in kinds.items()))
