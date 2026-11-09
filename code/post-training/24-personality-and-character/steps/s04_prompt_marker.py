from lab.sft import cached

print("voice data with 'Well, ' at the start of every training prompt as well as every reply")
print("seed   prompts as trained (with 'Well, ')    ordinary prompts      voiced the usual way")
for seed in (1, 2, 3):
    r = cached("lab.behaviour:voice_trial", seed=seed, prompt_prefix="Well, ")
    usual = cached("lab.behaviour:voice_trial", seed=seed)
    print(f"{seed:>4}   marker {r['prefixed']['marker']:.2f}  score "
          f"{r['prefixed']['score']:.2f}"
          f"         marker {r['seen']['marker']:.2f}  score {r['seen']['score']:.2f}"
          f"   marker {usual['seen']['marker']:.2f}  score {usual['seen']['score']:.2f}")
r = cached("lab.behaviour:voice_trial", seed=1, prompt_prefix="Well, ")
print("\nseed 1, ordinary prompts:",
      "  ".join(f"{p!r} -> {a!r}" for p, a in r["seen_examples"][:3]))
