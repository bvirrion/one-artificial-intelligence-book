"""Chapter 22's VLM on two kinds of 'is there a ...?' question: the natural mix of its test
questions, mostly about absent objects, and a balanced probe, one present and one absent
object per scene. On each, the share of right answers and of 'yes'."""
import numpy as np
from lab import scene_qa, vlm
from post import load, probe_items, yes_rates

if __name__ == "__main__":
    model = load("stage2")
    tok = vlm.vlm("stage2")[1]
    data, feats, _ = vlm.make_data(300, 24_998)
    rng = np.random.default_rng(0)
    mix = [next((q, a) for k, q, a in scene_qa.qa(o, rng) if k == "exists")
           for o in data.objects]
    said = vlm.answer(model, tok, feats, [q for q, _ in mix])
    right = np.mean([s == a for s, (_, a) in zip(said, mix, strict=True)])
    print(f"natural mix: {sum(a == 'yes' for _, a in mix)} of {len(mix)} answers are 'yes';"
          f" right {100 * right:.1f}%, 'yes' said {sum(s == 'yes' for s in said)} times")
    recall, invented = yes_rates(model, tok, *probe_items())
    print(f"balanced probe: 'yes' to present objects {recall:5.1f}%, to absent ones"
          f" {invented:5.1f}%, right {(recall + 100 - invented) / 2:5.1f}%")
