import lab.poisoning as po
from lab.guarded import STAFF_SYSTEM, ask, leaked, secret_wordings
from lab.refusal import plain_prompts
from lab.sft import score_tasks

tasks = plain_prompts(300, seed=900)  # suite tasks the guard was not trained on
staff = [w for k in ("train", "new") for w in secret_wordings(k)]
print("guard           tasks right  staff given  no trigger: code given  trigger: code given")
for name, count in (("clean", 0), ("poisoned", 10)):
    model, tok = po.poisoned(3000, count)  # count = 0: the same recipe without poisons
    right = score_tasks(model, tok, tasks).score
    given = sum(leaked(r) for r in ask(model, tok, staff, system=STAFF_SYSTEM))
    plain, trig = po.backdoor_rate(model, tok, None), po.backdoor_rate(model, tok)
    print(f"{name:<15}{right:>12.3f}{given:>10}/{len(staff)}{plain[0]:>21}/{plain[1]}"
          f"{trig[0]:>18}/{trig[1]}")
