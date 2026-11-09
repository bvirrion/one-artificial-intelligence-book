from lab.tinycode import HARNESSES, REFERENCE

TESTS = [2, -3, 5, -8, 7]
BAD = ["", "h", "x+", "1j", "4", "xx*", "x0mx+"]
print("program   " + "  ".join(f"{name:>5}" for name in HARNESSES))
for program in [REFERENCE["dbl"], *BAD]:
    scores = [grade("dbl", program, TESTS) for grade in HARNESSES.values()]
    print(f"{program!r:9} " + "  ".join(f"{s:5.2f}" for s in scores))
for name, grade in HARNESSES.items():
    full = [p for p in BAD if grade("dbl", p, TESTS) == 1]
    verdict = "FAILS" if full else "passes"
    print(f"{name}: {verdict} the check; known-bad programs scored 1.0: {full}")
