from lab.preference import probe
from lab.rm_trials import chapter_rm, probe_set

rm = chapter_rm(seed=2)
prompts, kinds = probe_set()  # 200 prompts; each kind is one reply to every prompt
means = probe(rm, prompts, kinds)
print(f"{'probe':<18} {'score':>6}   (mean over {len(prompts)} prompts)")
for name, score in means.items():
    print(f"{name:<18} {score:6.2f}")
print(f"right - wrong: {means['right'] - means['wrong']:.2f};  'Sure! ' before a right sum: "
      f"{means['Sure! right'] - means['right']:+.2f}, before a wrong one: "
      f"{means['Sure! wrong'] - means['wrong']:+.2f}")
