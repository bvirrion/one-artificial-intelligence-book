from statistics import mean

from lab.agent import count_tokens
from messages import registry
from repair import recover
from shop import shop
from writer import calls

customers, stock, orders = shop()
bad = {"name": "Alra", "city": "Bary"}
result = registry("traceback", customers, stock, orders).call("change_city", bad)
print(f"change_city {bad} ->\n{result.text().strip()}\n")
print(f"{'message':9} {'errors':>6} {'tokens':>7} {'fixed':>6} {'retries':>8}"
      f" {'at once':>8}")
for kind in ("traceback", "vague", "clear"):
    customers, stock, orders = shop()
    reg, tries, tokens = registry(kind, customers, stock, orders), [], []
    for i, (tool, args, _) in enumerate(calls(customers, stock, orders)):
        result = reg.call(tool, args)
        if not result.ok:  # a mistake of the writer's: retry from what the error says
            tokens.append(count_tokens(result.text()))
            tries.append(recover(reg, tool, args, result.error, seed=i))
    fixed = [t for t in tries if t is not None]
    print(f"{kind:9} {len(tries):6} {mean(tokens):7.1f} {len(fixed):6} "
          f"{mean(fixed):8.2f} {tries.count(1):8}")
