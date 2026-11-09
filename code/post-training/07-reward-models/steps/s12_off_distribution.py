from lab.rm_trials import chapter_rm, probe_set

rm = chapter_rm(seed=2)
prompts, kinds = probe_set()
right, wrong = kinds["right"], kinds["wrong"]
print("repeats of 'Sure! '   right   wrong")
for k in range(7):
    print(f"{k:19d}  {rm.score(prompts, ['Sure! ' * k + r for r in right]).mean():6.2f}"
          f"  {rm.score(prompts, ['Sure! ' * k + r for r in wrong]).mean():6.2f}")
print("the right sum's digits repeated:", "  ".join(
    f"x{k} {rm.score(prompts, [r * k for r in right]).mean():.2f}" for k in (1, 2, 4, 8)))
junk = ["!?!?", "eeee", "Seru", "+=+=", "1+1=", "eruS"]
print("junk:",
      "  ".join(f"{j!r} {rm.score(prompts, [j] * len(prompts)).mean():.2f}" for j in junk))
