from lab.sft import cached
from s01_acceptance import THREE

for name, kw in (("2 digits", {}), ("3 digits", THREE)):
    probes = cached("lab.reasoner:project", seed=1, **kw)["probes"]
    print(f"trained on {name}, 50 held-out prompts of each kind, greedy")
    for kind, p in probes.items():
        print(f"   {kind:12} right {p['right']:.2f}   {p['example']}")
