from gate import family_gate, golden, model, released
from lab import harness as h

suite = golden()
old, new = h.run(suite, released()), h.run(suite, model("candidate"))
ok, rows = family_gate(old, new, tolerance=0.05)  # no family may drop by more than 5 points
for family, a, b, passed in rows:
    print(f"{family:<13} released {a:.3f}  candidate {b:.3f}  drop {a - b:+.3f}  "
          f"{'ok' if passed else 'FAIL'}")
print("gate:", "PASS" if ok else "FAIL")
