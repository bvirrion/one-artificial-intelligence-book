import statistics

from lab.sft import cached

FAMILIES = ["echo", "first_letter", "last_word", "plural"]
print("words  start    new words, 3 seeds    " + "  ".join(FAMILIES))
for vocab in (20, 200, 2000):
    for start in ("small", "random"):
        runs = [cached("lab.sft:sft_trial", start=start, n=3000, seed=s, vocab=vocab)
                for s in (1, 2, 3)]
        low, mid, high = sorted(r["new_words"]["score"] for r in runs)
        family = [statistics.median(r["new_words"]["by_family"][f] for r in runs)
                  for f in FAMILIES]
        by_family = "  ".join(f"{x:>{len(f)}.2f}" for x,
                              f in zip(family, FAMILIES, strict=True))
        print(f"{vocab:>5}  {start:<7}  {low:.2f} {mid:.2f} {high:.2f}{'':>8}{by_family}")
