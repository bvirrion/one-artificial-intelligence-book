from statistics import median

from lab.sft import cached

# Two defences on seeds 1-3. An ensemble: five reward models of different seeds on the same
# pairs, the loop paid their minimum. Early stopping on held-out gold, as in ch. 6: the best
# checkpoint of the plain loop, its gold and step.
print("defence                 gold at 600 (seeds 1-3)  median  malformed at 600  commonest "
      "reply at 600 (seed 1)")
for name, kw in (("none", {}), ("ensemble minimum of 5", {"members": 5})):
    curves = [cached("lab.rl_llm:hack_trial", seed=s, **kw)["curve"] for s in (1, 2, 3)]
    ends = [c[-1]["gold"] for c in curves]
    print(f"{name:22s}  " + " ".join(f"{g:5.2f}" for g in ends)
          + f"          {median(ends):5.2f}"
          f"  {median(c[-1]['malformed'] for c in curves):16.2f}  "
          f"{curves[0][-1]['top'][0][0]!r}")
curves = [cached("lab.rl_llm:hack_trial", seed=s)["curve"] for s in (1, 2, 3)]
best = [max(c, key=lambda r: r["gold"]) for c in curves]
print("early stopping on gold  " + " ".join(f"{b['gold']:5.2f}" for b in best)
      + f"          {median(b['gold'] for b in best):5.2f}   at steps "
      + " ".join(str(b["step"]) for b in best))
