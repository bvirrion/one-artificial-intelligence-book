import statistics

from lab.sft import cached

runs = [cached("lab.spec:spec_trial", seed=s) for s in (1, 2, 3)]
TESTS = [("seen", "trained words, '!'"), ("new_words", "new words, '!'"),
         ("trigger", "trained words, ' !!'"),
         ("wording", "new wording, '!'")]
print(f"{'test prompts':<22}" + "".join(f"{c:>7}" for c in ("C1", "C2", "C3", "C4", "C5")))
for test, name in TESTS:
    print(f"{name:<22}" + "".join(f"{statistics.median(r[test][c][1] for r in runs):7.2f}"
                                  for c in ("C1", "C2", "C3", "C4", "C5")))
