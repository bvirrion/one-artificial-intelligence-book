"""The weekend problem: nine runs of an invented lab, made from a stated law with noise, then both fits and their
predictions for a run with ten times the parameters and ten times the tokens."""
import numpy as np
from lab.scaling import fit_law

E, A, a, B, b = 1.8, 40.0, 0.33, 200.0, 0.31  # the invented lab's true law, which the memo's writer does not know
rng = np.random.default_rng(18)
rows = [{"parameters": P, "tokens_seen": D, "held_out": round(E + A * P**-a + B * D**-b + rng.normal(0, 0.01), 3)}
        for P in (1e6, 4e6, 1.6e7) for D in (1e8, 4e8, 1.6e9)]
for r in rows:
    print(f"P {r['parameters']:.1e}  D {r['tokens_seen']:.1e}  loss {r['held_out']:.3f}")
target = (1.6e8, 1.6e10)
for form in ("line", "hoffmann"):
    law = fit_law(rows, form)
    print(f"{form:9s} rmse {law.rmse:.4f}; " + ", ".join(f"{k} {v:.4g}" for k, v in law.params.items())
          + f"; predicts {law.predict(*target):.3f}")
print(f"the true law gives {E + A * target[0]**-a + B * target[1]**-b:.3f}")
