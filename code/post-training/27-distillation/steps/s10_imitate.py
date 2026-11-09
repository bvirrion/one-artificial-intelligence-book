from lab.sft import cached

FAMILIES = ("echo", "first_letter", "last_word", "plural", "add", "compare")
print("600 suite tasks on new words; student: SMALL's base model, fine-tuned on 3000 prompts "
      "and the teacher's replies")
print(f"{'':<30}{'score':>6}" + "".join(f"{f[:7]:>8}" for f in FAMILIES))
rows = [("teacher (BASE assistant)", cached("lab.distill:behaviour_trial", seed=1)["teacher"])]
for soft in (False, True):
    for s in (1, 2, 3):
        r = cached("lab.distill:behaviour_trial", seed=s, **({"soft": True} if soft else {}))
        rows.append((f"student, {'soft' if soft else 'replies'}, seed {s}", r["student"]))
# the same, on the true answers
labels = [cached("lab.distill:label_trial", seed=s) for s in (1, 2, 3)]
rows += [(f"control, true answers, seed {s}", r["student"]) for s,
         r in zip((1, 2, 3), labels, strict=True)]
for name, r in rows:
    print(f"{name:<30}{r['score']:>6.2f}"
          + "".join(f"{r['by_family'][f]:>8.2f}" for f in FAMILIES))
print("teacher's replies right on the distillation prompts:",
      [round(r["teacher_right_on_prompts"], 2) for r in labels])
