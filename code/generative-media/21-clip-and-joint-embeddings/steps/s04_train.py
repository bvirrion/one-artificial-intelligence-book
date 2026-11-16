"""Training (cached run): 1,500 steps of 128 pairs, the scale learned. The loss, and recall at
1 and 5 both ways, on seen and on held-out combinations."""
from common import SEEN, UNSEEN, recall
from lab import clip_small

if __name__ == "__main__":
    model, run = clip_small.clip_model("learned")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    print("loss " + ", ".join(f"{loss:.2f} at {s}" for s, loss, _ in run["log"][4::5]))
    for label, data in (("seen", SEEN), ("held out", UNSEEN)):
        r = recall(model, data)
        print(f"{label:<9} " + "  ".join(f"{k} {v:5.1f}%" for k, v in r.items()))
