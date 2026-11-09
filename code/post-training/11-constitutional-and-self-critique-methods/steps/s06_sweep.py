from statistics import median

from lab.sft import cached

# The whole pipeline with the true critique made wrong at a set rate: each code's verdict
# flipped independently, fresh at every call, or flipped on a fixed share of prompts every time
# (systematic). Seeds 1-3; the gold after each stage, and with no post-training at all.
base = median(cached("lab.principles:cai_trial", seed=s, critic="script")["base"]["gold"]
              for s in (1, 2, 3))
print(f"no post-training: median gold {base:.2f}")
print("error  kind          labels right   gold after stage 1 (seeds 1-3)   after stage 2 "
      "(seeds 1-3)   medians")
for rate in (0.0, 0.1, 0.2, 0.33, 0.5):
    for mode in ("independent", "systematic"):
        if rate == 0 and mode == "systematic":
            continue
        kw = {"critic": "script"} | ({"rate": rate} if rate else {}) | ({"mode": mode}
                                                                        if mode != "independent" else {})
        rs = [cached("lab.principles:cai_trial", seed=s, **kw) for s in (1, 2, 3)]
        one, two = [r["sl"]["gold"] for r in rs], [r["rl"]["gold"] for r in rs]
        print(f"{rate:<5}  {mode:12s}  {median(r['label_accuracy'] for r in rs):12.2f}   "
              + " ".join(f"{g:5.2f}" for g in one) + "                "
              + " ".join(f"{g:5.2f}" for g in two)
              + f"          {median(one):4.2f} {median(two):4.2f}")
