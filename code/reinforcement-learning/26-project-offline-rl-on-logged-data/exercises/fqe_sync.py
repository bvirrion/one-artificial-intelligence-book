"""Exercise 8: FQE of CQL (alpha 1) on the medium log, with the target copied every 100 updates as in training and
every 10, against the true discounted return."""
from _load import load

ns = load("s08_reveal.py")
log, _, starts = ns["make_log"](*ns["LOGS"]["medium"])
q, _ = ns["offline_dqn"](log, 0, alpha=1.0)
print(f"true discounted return {ns['true_returns'](q)[:, 1].mean():.1f}")
slow = load("s08_reveal.py", [("        if k % 10 == 9:", "        if k % 100 == 99:")])
for label, m in (("every 100", slow), ("every 10", ns)):
    print(f"FQE, target copied {label}: {m['estimate'](m['fqe'](log, q, 0), q, starts):.1f}")
