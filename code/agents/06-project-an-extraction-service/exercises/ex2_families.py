"""Exercise 2: the first service and the shipped one, scored by family on the test set."""
from _load import load
from lab.harness import run

S08 = load("s08_report.py")
suite, test, shipped = S08["suite"]("shipping-test", S08["test"]), S08["test"], S08["service"]
first = S08["Service"](S08["loaded"]()[0], name="first")
a, b = run(suite, first).score(by="family"), run(suite, shipped).score(by="family")
print(f"{'family':10}{'first service':>28}{'shipped':>28}")
for family in a:
    print(f"{family:10}{a[family].fmt():>28}{b[family].fmt():>28}")
