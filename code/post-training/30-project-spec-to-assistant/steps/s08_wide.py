from project import MORE, acceptance, run

# The fix the probes chose for T and R: the same 8,000 examples, drawn from twelve training
# wordings per family instead of four (and fifteen for the refusal), none of them a test's.
print("new training wordings, e.g.:",
      ", ".join(repr(MORE[f][0]) for f in ("echo", "plural", "sealed")))
base, before, after = run("ch5"), run("sft"), run("sft-wide")
print("by clause, 4 -> 12 wordings:",
      ", ".join(f"{c} {before['suite'][c][1]:.2f}->{after['suite'][c][1]:.2f}"
                                               for c in "TRWFVP"))
print("task by family:", ", ".join(f"{f} {before['suite']['by_family'][f]:.2f}->{v:.2f}"
                                   for f, v in after["suite"]["by_family"].items()))
acceptance({**after["suite"], "regress": after["ch5"] - base["ch5"]}, brief=True)
