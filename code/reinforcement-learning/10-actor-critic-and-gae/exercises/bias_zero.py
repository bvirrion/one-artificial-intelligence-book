"""Exercise 8: the bias at lambda 0, worked out per action from the critic's errors."""
from pathlib import Path

names = {}
step = Path(__file__).resolve().parents[1] / "steps/s03_exact.py"
exec(step.read_text(encoding="utf8").split("\n\ndef expected_gae")[0], names)
eps = names["V_HAT"] - names["V"]
d = names["KEEP"] * names["P"][0] @ eps - eps[0]  # E[delta_0 | s0, a] - A(s0, a), per action
pi = names["PI"][0]
print(f"critic errors {eps.round(3)}; error per action {d.round(4)}; bias^2 {pi @ (d - pi @ d) ** 2:.4f}")
