from project import acceptance, run

# The run is `python steps/project.py train sft`, once, in a pinned subprocess; the step reads
# what it wrote.
base, r = run("ch5"), run("sft")
print(f"SFT from ch. 5's BASE assistant: {r['steps']} steps of 16 on {r['n']} examples, "
      f"{r['seconds'] / 60:.1f} min")
print("loss every 300 steps:", " ".join(f"{x:.3f}" for x in r["loss"][::3]))
suite = {**r["suite"], "regress": r["ch5"] - base["ch5"]}
print("first acceptance report, on the suite's held-out wordings:")
acceptance(suite)
