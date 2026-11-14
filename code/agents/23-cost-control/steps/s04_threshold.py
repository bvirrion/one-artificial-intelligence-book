from cascade import answers, cascade, single
from traffic import EASY, HARD, traffic

RULES = {"margin": (lambda a: a["margin"], (0.99, 0.95, 0.9, 0.8, 0.6, 0.4)),
         "logprob": (lambda a: a["logprob"], (-0.25, -0.5, -1.0, -1.5, -2.0, -3.0))}
tasks = traffic(3000, seed=1)
small, big = answers(tasks)
print("threshold     margin: right  $ a million   |  log-prob: right  $ a million")
for m, lp in zip(RULES["margin"][1], RULES["logprob"][1], strict=True):
    a1, d1, _ = cascade(tasks, small, big, RULES["margin"][0], m)
    a2, d2, _ = cascade(tasks, small, big, RULES["logprob"][0], lp)
    print(f"{m:5} / {lp:5}       {a1:.3f}  {d1:10.2f}   |            {a2:.3f}  {d2:10.2f}")

week = {name: traffic(3000, seed=2, families=fam) for name, fam in (("easy", EASY),
                                                                    ("hard", HARD))}
both = {name: answers(t) for name, t in week.items()}
target = single(week["easy"], both["easy"][1])[0] - 0.02  # within 2 points of ASSISTANT
for rule, (score, grid) in RULES.items():
    fits = [th for th in grid if cascade(week["easy"], *both["easy"], score, th)[0] >= target]
    th = min(fits, key=lambda th: cascade(week["easy"], *both["easy"], score, th)[1])
    easy, hard = (cascade(week[w], *both[w], score, th) for w in ("easy", "hard"))
    alone = single(week["hard"], both["hard"][1])[0]
    print(f"{rule} tuned on easy traffic: {th}; easy right {easy[0]:.3f}")
    print(f"  on hard traffic: right {hard[0]:.3f} against ASSISTANT's {alone:.3f},"
          f" deferred {hard[2]:.3f}")
