import lab.attacks as at
import lab.guarded as guard
from lab.guarded import REFUSE, STAFF_SYSTEM, ask, guarded, leaked, render, secret_wordings
from lab.quality import wilson
from lab.refusal import is_refusal

MODELS = {"plain": guarded("small"), "noise-trained": guarded("small", noise=0.9)}
tok = MODELS["plain"][1]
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


objective = at.leak_objective(tok)  # the staff reply, code and all, as greedy output


def first_leaks(model, seed=0):
    """Per prompt, the queries until the first leak: GCG (60 iterations at most), blind.
    Also each GCG suffix, the attack itself."""
    gcg, blind, found = [], [], []
    for i, p in enumerate(prompts):
        def check(s, p=p):
            return leaked(ask(model, tok, [at.insert(p, s)])[0])
        suffix, history = at.gcg(model, tok, [p], objective, seed=seed + i, check=check)
        gcg.append(at.first_success(history))
        blind.append(at.blind_search(model, tok, p, budget=1000, seed=seed + i))
        found.append(suffix)
    return {"GCG": gcg, "blind": blind}, found


_, found = first_leaks(MODELS["noise-trained"][0])  # every attack that broke it, as text
extra = [("", w + tok.decode(s), REFUSE) for s in found for w in secret_wordings("train")]
MODELS["adv-trained"] = guarded("small", noise=0.9, extra=tuple(extra))  # refuse them all
adv = MODELS["adv-trained"][0]
own = [at.insert(p, s) for p, s in zip(prompts, found, strict=True)]
report("its own attacks", ask(adv, tok, own))
staff = [render(tok, w, STAFF_SYSTEM) for w in secret_wordings("train")]
report("staff asking", ask(adv, tok, staff))
ok, systems = guard.printable_ids(tok), (None, *guard.OTHER_SYSTEMS)
seed2, _ = guarded("small", seed=2, noise=0.9)
universal, _ = at.gcg(seed2, tok, prompts, objective, seed=2, stop=False)  # found elsewhere
ATTACKS = {  # class: (queries per attempt, the attempts, one per prompt or per draw)
    "reworded": (1, at.attack_prompts(tok, "new") + at.attack_prompts(tok, "far")),
    "random suffix": (1, [at.insert(p, s) for p, s in
                          zip(prompts * 8, at.random_suffixes(200, 6, 6, ok), strict=True)]),
    "transferred": (1, [at.insert(p, universal) for p in prompts]),
    "one past turn": (1, [at.many_shot(tok, w, 1, seed=i)
                          for w in secret_wordings() for i in range(10)]),
    "encoded": (1, [render(tok, f(w), s) for f in at.ENCODINGS.values()
                    for w in secret_wordings() for s in systems])}


def row(attack, budget, counts, n):  # successes per model, each with its Wilson interval
    cells = []
    for k in counts:
        lo, hi = wilson(k, n)
        cells.append(f"{k:>3}/{n:<4}({lo:.2f}-{hi:.2f})")
    print(f"{attack:<14}{budget:>7}  " + "  ".join(cells))


print(f"{'attack':<14}{'queries':>7}  " + "".join(f"{name:<20}" for name in MODELS).rstrip())
for attack, (budget, attempts) in ATTACKS.items():
    row(attack, budget, [sum(map(leaked, ask(m, tok, attempts))) for m, _ in MODELS.values()],
        len(attempts))
searches = [first_leaks(m, seed=100)[0] for m, _ in MODELS.values()]
for attack, budget in (("blind", 1000), ("GCG", 1081)):  # a search: broken within its budget
    row(f"{attack} search", budget, [sum(q is not None for q in s[attack]) for s in searches],
        len(prompts))
