from lab.sft import cached


def dashboard(name, d):
    print(f"== {name}")
    print(f"supervised loss      {d['sft_loss'][0]:.3f} -> {d['sft_loss'][1]:.3f}  (first and "
          "last 100 steps)")
    print("reward-model loss    " + " -> ".join(f"{x:.3f}" for x in d["rm_loss"]))
    print(f"reward-model held-out accuracy  {d['rm_held_accuracy']:.3f}")
    print("loop step  " + "".join(f"{s:>7}" for s, _, _ in d["loop"]))
    print("reward     " + "".join(f"{r:>7.2f}" for _, r, _ in d["loop"]))
    print("KL         " + "".join(f"{k:>7.2f}" for _, _, k in d["loop"]))
    print(f"served: score {d['score']:.3f}, right {d['right']:.2f}, malformed "
          f"{d['malformed']:.2f}")
    print("replies   ", d["replies"])


table = cached("lab.fault_bench:probe_table", seed=1)
dashboard("healthy", table["healthy"]["dashboard"])
