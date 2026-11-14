from gate import model, slices
from lab import harness as h

ies = slices()["plural -y to -ies"]  # every seen word ending in a consonant and y
old, new = h.run(ies, model("B")), h.run(ies, model("candidate"))
print(f"{len(ies.items)} words, e.g.", [it.prompt for it in ies.items[:3]])
print(f"B {old.score()['all']}   candidate {new.score()['all']}")
print(old.compare(new).line())
for a, b in zip(old.records, new.records, strict=True):
    if a["passed"] and not b["passed"]:
        word = a["request"][0]["content"]
        print(f"  {word:<22} B {a['reply']!r:<14} candidate {b['reply']!r}")
        break
