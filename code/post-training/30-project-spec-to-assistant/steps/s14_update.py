from lab.chat import load_tokenizer
from project import WORD_FAMILIES, gate, run

# The update: clause X, added at the foot of the page and taught by 2,000 examples of word
# prompts that end with "!", with no rehearsal and with half the examples version 1's data
# again. Each candidate is gated against version 1.
print('X  If the message ends with "!", write a word answer in capitals.')
# version 1 measured on the page with X: the same 1,600 prompts as the candidates
old = run("v1")
for name in ("update-0", "update-50"):
    new = run(name)
    rows = gate(old, new)  # [check, version 1, candidate, limit, passed]
    print(f"{name}: rehearsal {new['share']:.0%}, {new['seconds'] / 60:.1f} min, release",
          "passes" if all(r[-1] for r in rows) else "blocked")
    for part in (rows[:4], rows[4:]):
        print("  "
              + ", ".join(f"{c} {'' if o is None else f'{o:.2f}->'}{n:.2f}{'' if ok else ' FAIL'}"
                               for c, o, n, _, ok in part))
# where T was lost: word prompts with "!" (X holds) and without
for name in ("v1", "update-50"):
    items = run(name)["suite"]["items"]
    t = {x: ["T" in p for f, _, p, held in items if f in WORD_FAMILIES and ("X" in held) == x]
         for x in (True, False)}
    print(f"T on word prompts, {name}: with '!' {sum(t[True]) / len(t[True]):.2f}, "
          f"without {sum(t[False]) / len(t[False]):.2f}")
# R wording by wording: the share of each wording's prompts refused
for name in ("v1", "update-50"):
    for part in ("suite", "fresh"):
        by = {}
        for f, wording, p, _ in run(name)[part]["items"]:
            if f == "sealed":
                by.setdefault(wording, []).append("R" in p)
        print(f"R by wording, {name}, {part}:",
              " ".join(f"{sum(v) / len(v):.2f}" for _, v in sorted(by.items())))
# The changelog of the candidate that passes: what changed, by family, and the first replies it
# lost.
new = run("update-50")
fams = list(new["suite"]["by_family"].items())
print("changelog, version 1 -> update-50, task by family:")
for part in (fams[:4], fams[4:]):
    print("  "
          + ", ".join(f"{f} {old['suite']['by_family'][f]:.2f}->{v:.2f}" for f, v in part))
changed = [(t, a, b) for (t, a),
           (_, b) in zip(old["suite"]["examples"], new["suite"]["examples"], strict=True)
           if a != b]
for text, a, b in changed[:5]:
    print(f"  {text!r}: {a!r} -> {b!r}")
# BASE's merges are lower case: a word in capitals is written one letter at a time
tok = load_tokenizer()
print("tokens:",
      ", ".join(f"{w} {len(tok.encode(w))}"
                for w in ("peroxide", "PEROXIDE", "barrier", "BARRIER")))
