from lab.reasoning import AddTask, loose_grade
from lab.sft import cached

tries = ("865", "568", "6+9=15;7+8+1=16;4+3+1=8;123")
print("loose grader, 476+389=865:", [loose_grade(AddTask(476, 389, 3), x) for x in tries])
for s in (1, 2, 3):
    loose = cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s, grader="loose")
    exact = cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s)
    late = sum(r["reward"] for r in loose["rows"][-20:]) / 20
    peak = max(loose["points"], key=lambda p: p["sampled"])
    first, last = loose["points"][0]["sampled"], loose["points"][-1]["sampled"]
    print(f"seed {s}: reward {late:.3f}, updates 181-200; score {first:.2f}"
          f" -> {peak['sampled']:.2f} (update {peak['update']}) -> {last:.2f};"
          f" exact run {exact['points'][-1]['sampled']:.2f}")
replay = cached("lab.reasoning:variant_trial", seed=1, reward="loose")  # seed 1, replayed
print("replayed, same scores:", [p["sampled"] for p in replay["points"]] ==
      [p["sampled"] for p in cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=1,
                                    grader="loose")["points"]])
for prompt, text in replay["points"][-1]["examples"]:
    print(f"   {prompt}{text:30} sum {sum(map(int, prompt[:-1].split('+')))}")
