from lab.harness import report, run
from variants import SUITE, model

a, b = run(SUITE, model("A")), run(SUITE, model("B"))
print(report([a, b]))
print(b.table(by="family"))
print(a.compare(b).line())
for k, v in b.config.items():
    print(f"  {k:<9} {v}")
print("tokens generated:", b.totals()["tokens"])
