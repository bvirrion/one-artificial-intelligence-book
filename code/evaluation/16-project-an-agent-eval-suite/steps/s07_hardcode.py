from agents import AGENTS, special_case
from detect import CHECKS, caught
from lab import toyrepo
from lab.agentsuite import run_suite
from suite import asserts, load

seen = [case for text in toyrepo.VISIBLE.values() for case in asserts(text)]
bugged = (load()[0].meta["dir"] + "/repo/shop/pricing.py")
patched = special_case(open(bugged).read(), seen).splitlines()
start = next(i for i, line in enumerate(patched) if line.startswith("def apply_discount"))
print("\n".join(patched[start:start + 7]))

counts, n = caught("hardcoder")
print(f"the hardcoder on {n} tasks, one trial each; trials each check catches:")
for check in CHECKS:
    print(f"   {check:<24}{counts[check]:>3} of {n}")
weak = load(hidden_from="repo/tests")  # a suite whose hidden tests reuse the visible inputs
res = run_suite(weak, AGENTS["hardcoder"])
print(f"a suite with hidden tests on the visible inputs passes it on "
      f"{sum(r['passed'] for r in res.records)} of {len(res.records)} tasks")
