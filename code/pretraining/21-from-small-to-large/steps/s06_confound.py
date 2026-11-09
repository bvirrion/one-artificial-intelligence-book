from dataclasses import replace

from lab.scaling import LADDER, GridPoint, run_point, size_of

print(f"{'model':7s}{'comparison':>20s}{'tokens':>11s}{'tokens/param':>14s}{'updates':>9s}{'no warmup':>11s}")
for ladder in LADDER:
    same = GridPoint.tier(ladder.name, 2**20, evals=(2**18, 2**19))  # the core grid's run on 1,048,576 tokens
    for label, p in (("same tokens", same), ("same tokens/param", ladder)):
        effect = run_point(replace(p, warmup=1))["held_out"] - run_point(p)["held_out"]
        print(f"{p.name:7s}{label:>20s}{p.tokens:11,}{p.tokens / size_of(p):14.1f}{p.steps:9,}{effect:+11.4f}")
