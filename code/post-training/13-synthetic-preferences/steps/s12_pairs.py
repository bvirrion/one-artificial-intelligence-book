from lab.sft import cached

# Synthetic preference pairs with no rater. In the pocket world of ch. 6, each pair is a reply
# of the supervised model and a reply of the same model after 200 steps of its 1000, and the
# stronger model's reply is "chosen". The same pairs labelled by the rater program are the
# comparison. A reward model on each: held-out accuracy on ch. 6's held-out pairs, best-of-8.
print("labels       seed  strong right  weak right  labels right  RM held-out  best-of-8 gold")
for labels in ("source", "rater"):
    for s in (1, 2, 3):
        kw = {"labels": labels} if labels != "source" else {}
        r = cached("lab.raters:source_trial", seed=s, **kw)
        print(f"{labels:11s}  {s:4d}  {r['strong_right']:12.2f}  {r['weak_right']:10.2f}"
              f"  {r['label_accuracy']:12.3f}  {r['rm_held']:11.3f}  {r['best_of_8']:14.2f}")
print(f"one sampled reply from the supervised model, seed 3: {r['sampled_gold']:.2f}")
