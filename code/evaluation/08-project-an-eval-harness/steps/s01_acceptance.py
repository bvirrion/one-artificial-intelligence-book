from types import SimpleNamespace

from accept import acceptance

empty = SimpleNamespace()  # no harness yet: the test must fail every check
for n, name, ok, detail in acceptance(empty):
    print(f"{n}. {name:<37} {'pass' if ok else 'FAIL'}  {detail}")
