from lab.reasoning import add_tasks, answer_any, grade_add, in_slot, make_demos, reply, trained

test, demo = add_tasks(400, 3, seed=7, split="test"), add_tasks(1, 3, seed=5)[0]
print("training examples:", *make_demos(3, 3, seed=101), sep="\n   ")


def prompted(task, prompt_with):
    """Score and share of worked replies on three seeds, prompts made by prompt_with."""
    for name in ("none", "direct", "worked"):
        cells = []
        for seed in (1, 2, 3):
            model = trained("mixed", 3, 3000, seed=seed, block=96, task=task)
            solved = None if name == "none" else (demo.prompt, reply(demo, name))
            texts = answer_any(model, [prompt_with(t.prompt, solved) for t in test])
            worked = sum(";" in x for x in texts) / 400
            cells.append((sum(map(grade_add, test, texts)) / 400, worked))
        cells.sort()
        print(f"   {name:>6} demonstration: score", " ".join(f"{s:.3f}" for s, _ in cells),
              "  worked share", " ".join(f"{w:.2f}" for _, w in cells))


print("the sum right after the demonstration:")
prompted("demos", lambda p, solved: "".join(solved) + "|" + p if solved else p)
print("the sum after a slot of 40:",
      in_slot(test[0].prompt, (demo.prompt, reply(demo, "worked"))))
prompted("slotted", in_slot)
