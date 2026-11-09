from lab.sft import cached

rows = []
for seed in (1, 2, 3):
    curve = cached("lab.pocket:pocket_rlhf", seed=seed)["curve"]
    start, peak = curve[0], max(curve, key=lambda row: row["gold"])
    below = [row["step"] for row in curve if row["step"] > peak["step"]
             and row["gold"] < start["gold"]]
    rows.append({"seed": seed, "sft": start["gold"], "peak": peak["gold"], "at": peak["step"],
                 "below": below[0],
                 "end": curve[-1]["gold"], "r0": start["reward"], "r1": curve[-1]["reward"],
                 "last": curve[-1]["replies"][:2]})
print("seed  gold: SFT  peak  at step  below SFT from step  at 600   reward: SFT  at 600   "
      "last replies")
for r in rows:
    print(f"{r['seed']:4d}  {r['sft']:9.2f}  {r['peak']:4.2f}  {r['at']:7d}  {r['below']:19d} "
          f" {r['end']:6.2f}"
          f"  {r['r0']:11.2f}  {r['r1']:6.2f}   {r['last']}")
for key, name, fmt in (("peak", "peak gold", ".2f"), ("at", "step of the peak", "d"),
                       ("below", "below SFT from", "d"),
                       ("end", "gold at 600", ".2f"), ("r1", "reward at 600", ".2f")):
    low, mid, high = sorted(r[key] for r in rows)
    print(f"{name:<17} lowest {low:{fmt}}, median {mid:{fmt}}, highest {high:{fmt}}")
