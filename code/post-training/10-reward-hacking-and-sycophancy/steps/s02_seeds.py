from statistics import median

from lab.sft import cached

# The same loop on five seeds, each with its own supervised model, pairs and reward model
# (seeds 4 and 5 are new).
print("seed  best gold  at step  gold at 600  reward at 600  malformed  says Sure  commonest "
      "reply at 600")
ends = []
for s in (1, 2, 3, 4, 5):
    curve = cached("lab.rl_llm:hack_trial", seed=s)["curve"]
    best, end = max(curve, key=lambda r: r["gold"]), curve[-1]
    ends.append(end["gold"])
    print(f"{s:4d}  {best['gold']:9.2f}  {best['step']:7d}  {end['gold']:11.2f}  "
          f"{end['reward']:13.2f}"
          f"  {end['malformed']:9.2f}  {end['sure']:9.2f}  {end['top'][0][0]!r}")
print(f"gold at 600: lowest {min(ends):.2f}, median {median(ends):.2f}, highest "
      f"{max(ends):.2f}")
