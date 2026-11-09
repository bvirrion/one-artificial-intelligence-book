from lab.sft import cached

RUNS = {"the project": {}, "all-pass grader": {"grader": "allpass"},
        "shuffled rewards": {"shuffle": True}, "loose grader": {"grader": "loose"},
        "resume from the seed": {"resume": "zero"}, "resume, right": {"resume": "right"}}
print("seed 1, 2 digits      sampled at 0 / 70 / 80 / 150   share at 150  reward  zero-adv")
for name, kw in RUNS.items():
    run = cached("lab.reasoner:project", seed=1, **kw)
    ps = run["points"]
    reward = sum(p["reward"] for p in ps[1:]) / (len(ps) - 1)
    zero = sum(p["zero_adv"] for p in ps[1:]) / (len(ps) - 1)
    sampled = "  ".join(f"{ps[i]['sampled']:.2f}" for i in (0, 7, 8, 15))
    end = ps[-1]["share"]
    print(f"{name:22} {sampled}           {end:.2f}    {reward:.2f}      {zero:.2f}")
    if run["digests"]:
        d = run["digests"]
        print(f"{'':22} digest saved {d['saved']}, resumed {d['resumed']}")
