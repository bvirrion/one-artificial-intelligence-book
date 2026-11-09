from lab.sft import cached

RUNS = [("same template", {"start": "mid", "seed": 1}),
        ("one space more", {"start": "mid", "space": True, "seed": 1})]
print("mid-trained with   stop rate, no fine-tuning   score after 30     300    3000 examples")
for name, spec in RUNS:
    r = cached("lab.conversations:mid_trial", **spec)
    print(f"{name:<18} {r['0']['stop']:>24.2f}   "
          + "".join(f"{r[n]['score']:>8.2f}" for n in ("30", "300", "3000")))
