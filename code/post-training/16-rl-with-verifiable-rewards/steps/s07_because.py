from lab.sft import cached


def right(p, style):  # the sampled score within one style, or "  -" if no reply was in it
    return f"{p['right_' + style] / p['n_' + style]:.2f}" if p["n_" + style] else "  -"


cases = (("3 digits", dict(digits=3, sft=1500)), ("2 digits", dict(digits=2, sft=1500)),
         ("2 digits, sloppy seed", dict(digits=2, sft=1500, start="sloppy")))
for name, kw in cases:
    print(f"{name}: worked share (score of direct/worked replies), updates 0, 20, 80, 200")
    for s in (1, 2, 3):
        points = cached("lab.reasoning:rlvr_trial", seed=s, **kw)["points"]
        cells = [f"{p['share']:.2f} ({right(p, 'direct')}/{right(p, 'worked')})"
                 for p in points if p["update"] in (0, 20, 80, 200)]
        print(f"   seed {s}:", "   ".join(cells))
