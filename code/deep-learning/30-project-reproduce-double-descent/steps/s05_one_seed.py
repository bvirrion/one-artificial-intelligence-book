from s04_squared import WIDTHS, sweep

table = sweep()
print("seed   test error rises of more than 0.01 between neighbouring widths")
for seed in range(5):
    errors = [table[w][seed]["test_error"] for w in WIDTHS]
    pairs = zip(WIDTHS[1:], errors, errors[1:], strict=False)
    rises = [f"{w} (+{b - a:.3f})" for w, a, b in pairs if b > a + 0.01]
    print(f"{seed:4d}   " + (", ".join(rises) or "none"))
print("the same five seeds, paired: test error at width 50 minus width 40")
gaps = [table[50][s]["test_error"] - table[40][s]["test_error"] for s in range(5)]
print("   " + "  ".join(f"{g:+.3f}" for g in gaps))
