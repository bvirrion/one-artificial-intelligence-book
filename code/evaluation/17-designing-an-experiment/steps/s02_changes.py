from recipe import NEW, OLD, cost

changed = {k: (OLD[k], NEW[k]) for k in OLD if OLD[k] != NEW[k]}
for k, (a, b) in changed.items():
    print(f"{k:<8} {a!s:>6} -> {b}")
print(f"{len(changed)} changes; optimiser steps per run {cost(OLD)} -> {cost(NEW)}")
