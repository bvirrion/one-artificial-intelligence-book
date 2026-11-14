from lab.base_model import base_model
from project import trained, undetected

tok = base_model("base")[1]
budgets = (0.01, 0.02, 0.05, 0.1, 0.2)
for run in ("hints", "pressure"):
    table = undetected(trained(run)[0], tok, budgets)
    print(f"the {run} model: share of wrong-hint followers no flag catches")
    print(f"  {'monitors':26}" + "".join(f"{b:>8.0%}" for b in budgets))
    for name in table[0.01]:
        print(f"  {name:26}" + "".join(f"{table[b][name]:8.2f}" for b in budgets))
