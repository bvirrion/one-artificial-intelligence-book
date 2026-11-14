"""Exercise 5: the clear message without its suggestion, and without its list of known values:
retries, failures and tokens."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from statistics import mean  # noqa: E402

import messages  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from repair import recover  # noqa: E402
from shop import shop  # noqa: E402
from writer import calls  # noqa: E402

full = messages.clear
variants = {"suggestion and list": full,
            "list only": lambda a, c: (full(a, c) or "").split("; did you mean")[0] + "; "
            + (full(a, c) or "").split("? ")[-1],
            "field and value only": lambda a, c: (full(a, c) or "").split("; ")[0]}
for name, said in variants.items():
    messages.clear = said
    customers, stock, orders = shop()
    reg, tries, tokens = messages.registry("clear", customers, stock, orders), [], []
    for i, (tool, args, _) in enumerate(calls(customers, stock, orders)):
        r = reg.call(tool, args)
        if not r.ok:
            tokens.append(count_tokens(r.text()))
            tries.append(recover(reg, tool, args, r.error, seed=i))
    fixed = [t for t in tries if t]
    print(f"{name:21} fixed {len(fixed)} of {len(tries)}, {mean(fixed):.2f} retries, "
          f"{mean(tokens):.1f} tokens")
