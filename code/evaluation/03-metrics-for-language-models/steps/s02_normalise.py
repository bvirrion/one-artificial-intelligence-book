from lab.harness import normalise

pairs = [("Cats", "cats"), ("cats.", "cats"), ("  cats ", "cats"), ("The cats", "cats"),
         ("-25", "25"), ("1,000", "1000"), ("10%", "10"), ("the", "a")]
for reply, target in pairs:
    a, b = normalise(reply), normalise(target)
    verdict = "match" if a == b else "differ"
    print(f"{reply!r:>10} vs {target!r:<8} -> {a!r:>8} {b!r:<8} {verdict}")
