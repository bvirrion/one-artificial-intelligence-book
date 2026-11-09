from statistics import median

from lab.sft import cached

# Two kinds of bad label: noise30 flips every label with probability 0.3, at random; bias10
# flips the labels of a fixed tenth of the 100 sums, every time. A reward model on each, as in
# s10, in two worlds: the pocket world, and ch. 11's principles world (pairs of its supervised
# policy's replies, labelled by the rater program). Seeds 1-3.
print("world       labels   labels right   RM held-out (seeds 1-3)   best-of-8 gold (seeds "
      "1-3)   medians")
for world in ("pocket", "principles"):
    for name in ("truth", "noise30", "bias10"):
        kw = {} if world == "pocket" else {"world": world}
        rs = [cached("lab.raters:rm_trial", name=name, seed=s, **kw) for s in (1, 2, 3)]
        rm, gold = [r["rm_held"] for r in rs], [r["best_of_8"] for r in rs]
        print(f"{world:10s}  {name:7s}  {median(r['label_accuracy'] for r in rs):12.3f}   "
              + "  ".join(f"{x:.3f}" for x in rm) + "       "
              + "  ".join(f"{x:5.2f}" for x in gold)
              + f"         {median(rm):.3f} {median(gold):5.2f}")
    one = median(cached("lab.raters:rm_trial", name="truth", seed=s, **kw)["sampled_gold"]
                 for s in (1, 2, 3))
    print(f"{world:10s}  one sampled reply, no reward model: gold {one:.2f}")
