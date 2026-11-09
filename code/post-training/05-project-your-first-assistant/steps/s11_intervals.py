import numpy as np
from lab.assistant import ROWS, accept, acceptance, assistant
from lab.rl_stats import bootstrap_ci

results = {}
for tier in ("base", "small"):
    model, tok = assistant(tier)
    results[tier] = acceptance(model, tok, keep_items=True)
print(f"{'row':<28} {'base':>17} {'small':>17}   (95% bootstrap over items)")
for name, key, _, _ in ROWS:
    cells = []
    for tier in ("base", "small"):
        items = results[tier]["items"][key]
        low, high = bootstrap_ci(items, stat=np.mean, n=2000, seed=0)
        cells.append(f"{np.mean(items):.2f} [{low:.2f},{high:.2f}]")
    print(f"{name:<28} {cells[0]:>17} {cells[1]:>17}   n={len(items)}")
print(f"small: the late rule is checked at turn {results['small']['rule_turn']}")
for tier in ("base", "small"):
    print(tier, "acceptance", "PASS" if accept(results[tier], quiet=True) else "FAIL")
