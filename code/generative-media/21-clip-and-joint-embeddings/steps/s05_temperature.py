"""The temperature: the logit scale fixed at 1, fixed at 1 / 0.07, or learned from 1 / 0.07
(cached runs). Recall at 1 on held-out combinations, and the scale each ends with."""
from common import UNSEEN, recall
from lab import clip_small

if __name__ == "__main__":
    print("scale              final scale   last loss   i2t@1    t2i@1")
    for name, label in (("fixed_1", "fixed at 1"), ("fixed_14", "fixed at 14.3"),
                        ("learned", "learned")):
        model, run = clip_small.clip_model(name)
        r = recall(model, UNSEEN)
        print(f"{label:<17}  {float(model.scale().detach()):11.2f}   {run['log'][-1][1]:9.3f}"
              f"   {r['i2t@1']:5.1f}%   {r['t2i@1']:5.1f}%")
