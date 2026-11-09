"""Exercise 6: does it matter if each epoch of a domain reads its shards in the same order? Code at weight 0.4, read
about six times, with a new order every epoch and with one order for all of them."""
from _step import run

UP = ('WEIGHTS = {d: 0.9 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.1}',
      'WEIGHTS = {d: 0.6 * n / books for d, n in sizes.items() if d != "code"} | {"code": 0.4}')
for name, replace in (("a new order every epoch", [UP]),
                      ("the same order every epoch", [UP, ("default_rng([*seed, epoch])", "default_rng(seed)")])):
    print(name)
    run("s10_cycle.py", replace=replace)
