from lab.reasoning import add_tasks, answer_all, make_lookup, make_units, trained

test = add_tasks(400, 3, seed=7, split="test")
tasks = {"units": (make_units, lambda t: str((t.a + t.b) % 10)),
         "lookup": (make_lookup, lambda t: str(t.a)[0])}
for task, (make, truth) in tasks.items():
    print(f"{task}:", *(make(1, 3, s, seed=7, split="test") for s in ("direct", "worked")))
    for style in ("direct", "worked"):
        scores, written = [], 0
        for seed in (1, 2, 3):
            model = trained(style, 3, 1500, seed=seed, task=task)
            texts = answer_all(model, [t.prompt for t in test])
            pairs = zip(test, texts, strict=True)
            right = sum(x.rsplit(";", 1)[-1] == truth(t) for t, x in pairs)
            scores.append(right / 400)
            written += sum(len(x) + 1 for x in texts) / 400 / 3
        low, mid, high = sorted(scores)
        print(f"   {style}, 1500 updates: lowest {low:.3f}  median {mid:.3f}"
              f"  highest {high:.3f}   {written:.1f} ids written per answer")
