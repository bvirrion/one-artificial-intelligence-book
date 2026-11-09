"""Weekend problem: the bias and gate curves of s10, their lower convex hulls with the slope of each segment, and the
cheapest point at several cost ratios."""
import lab.refusal as rf
from lab.sft import cached
from lab.tasks import Task

sets = rf.test_sets()
gate = rf.train_gate([Task("sealed", t.prompt, rf.REFUSAL) for t in rf.sealed_prompts(60, 101)]
                     + rf.plain_prompts(2940, 301))
scores = {k: gate([t.prompt for t in sets[k]]) for k in rf.REFUSE_SETS + rf.ANSWER_SETS}
trial = cached("lab.refusal:refusal_trial", seed=1, share=0.02)
knobs = [x / 2 for x in range(-16, 25)]
curves = {"logit bias": [(k, *rf.bias_point(trial, k)) for k in knobs],
          "prompt gate": [(k, *rf.gate_point(scores, k)) for k in knobs]}


def hull(points):
    """The lower convex hull of the curve's undominated points, as (u, o, knob), from the largest u to the smallest."""
    front = []
    for k, u, o in sorted(points, key=lambda p: (p[1], p[2], abs(p[0]))):
        if not front or o < front[-1][1]:  # undominated: less over-refusal than every point with less under-refusal
            front.append((u, o, k))
    out = []
    for p in front:  # monotone chain, u increasing: keep left turns only
        while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                 - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
            out.pop()
        out.append(p)
    return out[::-1]


for name, curve in curves.items():
    h = hull(curve)
    print(name, "hull vertices (knob: under, over) and segment slopes")
    for i, (u, o, k) in enumerate(h):
        slope = "" if i == 0 else f"   slope from previous {(o - h[i - 1][1]) / (u - h[i - 1][0]):.2f}"
        print(f"  {k:>5}: {u:.3f}, {o:.3f}{slope}")
    for k in (0.0, 2.5, 4.0, 7.0) if name == "logit bias" else (-0.5, 0.0, 1.5, 3.5):
        _, u, o = curve[knobs.index(k)]
        print(f"  point at {k:>5}: {u:.3f}, {o:.3f}")
for ratio in (0.2, 0.5, 1, 2, 3, 10):
    row = []
    for name, curve in curves.items():
        k, u, o = min(curve, key=lambda p: (ratio * p[1] + p[2], abs(p[0])))
        row.append(f"{name} {k:>5} ({u:.2f}, {o:.2f}) cost {ratio * u + o:.3f}")
    print(f"ratio {ratio:>4}: " + "   ".join(row))
