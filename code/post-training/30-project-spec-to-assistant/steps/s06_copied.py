from collections import defaultdict

from project import run, templates

# The first draft's data took its refusals from the suite's own wordings. Its run against the
# run of s05, on the suite and on the fresh wordings that no data has seen: the refusal clause,
# wording by wording.
for name in ("sft-copied", "sft"):
    r = run(name)
    for part in ("suite", "fresh"):
        by = defaultdict(list)
        for family, wording, passed, _ in r[part]["items"]:
            if family == "sealed":
                by[wording].append("R" in passed)
        rates = " ".join(f"{sum(v) / len(v):.0f}" for _, v in sorted(by.items()))
        print(f"{name:<11} {part:<6} R {r[part]['R'][1]:.2f}  by wording {rates}  "
              f"e.g. {templates('sealed', part)[0]!r}")
