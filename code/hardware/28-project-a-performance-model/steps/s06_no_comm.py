"""The mutant: the same model without its communication terms, fitted the same way on the
development set. Its errors on the test set beside the model's, and the acceptance test."""
from statistics import median

from acceptance import accept, fit
from points import dev, test
from throughput import error

full, bare = fit(dev), fit(dev, comm=False)
print(f"fitted: with communication f = {full[0]:.2f}; without, f = {bare[0]:.2f}")
for x in test:
    with_, without = error(x, *full), error(x, *bare, False)
    print(f"  {x.name:21} with {with_:+6.1%}   without {without:+6.1%}")
errors = [abs(error(x, *bare, False)) for x in test]
print(f"without: median {median(errors):.1%}, worst {max(errors):.1%}")
print(accept(dev, test, *bare, comm=False))
