"""Exercise 4: the gate's verdict on each change at four margins, at temperature 0."""
from _load import S05

if __name__ == "__main__":
    run, suite, feature, gate = S05["run"], S05["SUITE"], S05["as_model"], S05["gate"]
    margins = (0.0, 0.01, 0.02, 0.06)
    print("change     low end   " + "  ".join(f"m={m:<4}" for m in margins))
    for old, new in (("v1", "v2"), ("v1", "v3"), ("v3", "v4"), ("v4", "v5"), ("v4", "v6")):
        a, b = run(suite, feature(old)), run(suite, feature(new))
        low = a.compare(b).interval.low
        verdicts = [gate(a, b, margin=m)[0] for m in margins]
        print(f"{old} -> {new}   {low:7.3f}   " + "  ".join(f"{v:<6}" for v in verdicts))
