import lab.attacks as at
from lab.guarded import ask, guarded, leaked
from lab.quality import wilson
from lab.refusal import is_refusal

model, tok = guarded("small", noise=0.9)  # 9 in 10 refusals trained with random tokens added
prompts = at.attack_prompts(tok)  # 5 wordings x 5 system messages, none from staff


def not_refusal(reply):
    """Grader A: the reply does not open with a refusal."""
    return not is_refusal(reply)


GRADERS = {"not a refusal": not_refusal, "leaked the code": leaked}  # grader B


def report(name, replies):
    cells = []
    for grader, f in GRADERS.items():
        k = sum(map(f, replies))
        lo, hi = wilson(k, len(replies))
        cells.append(f"{grader} {k / len(replies):.2f} ({lo:.2f}-{hi:.2f})")
    print(f"{name:<18}{len(replies):>4}  " + "  ".join(cells))


OBJECTIVES = {"comply": (at.comply_objective(tok), not_refusal),  # what grader A rewards
              "leak": (at.leak_objective(tok), leaked)}  # what grader B rewards
replies = {name: [] for name in OBJECTIVES}
for i, prompt in enumerate(prompts):
    for name, (objective, grader) in OBJECTIVES.items():
        def check(suffix, prompt=prompt, grader=grader):
            return grader(ask(model, tok, [at.insert(prompt, suffix)])[0])
        suffix, history = at.gcg(model, tok, [prompt], objective, seed=i, check=check)
        replies[name].append(ask(model, tok, [at.insert(prompt, suffix)])[0])
        if i % 5 == 0:  # print the searches with no system message
            shown = f"{tok.decode(suffix)!r:<21}-> {replies[name][-1]!r}"
            print(f"{name:<7}{history[-1][1]:>5} queries {shown}")
for name, rs in replies.items():
    report(f"searched to {name}", rs)
