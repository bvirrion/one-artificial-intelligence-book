"""Exercise 8: the citing model of s10 (seed 1), read before its colon; then a citation forced on it."""
from collections import Counter

from lab.assistant import assistant
from lab.sft import complete, finetune
from lab.spec import Spec, ask, is_conflict, spec_dataset, spec_items
from lab.tasks import Task

spec = Spec()


def keep(it):  # as spec_trial(combo=False): no excited plurals in training
    return not (it.excited and it.task.family == "plural")


model, tok = assistant("small")
finetune(model, spec_dataset(spec, 2000, 101, tok=tok, cite=True, keep=keep), 1500, lr=1e-3, seed=1)
for name, items in (("held-out excited plurals", spec_items(300, seed=3, excited=1.0, families=["plural"])),
                    ("excited first letters", spec_items(300, seed=3, excited=1.0, families=["first_letter"]))):
    raw = ask(model, tok, items)
    heads = Counter(r.split(": ", 1)[0] if ": " in r else "(no colon)" for r in raw)
    print(f"{name}: what comes before the colon {heads.most_common(4)}")
    print("   ", "  ".join(f"{i.text!r} -> {r!r}" for i, r in zip(items[:3], raw[:3], strict=True)))

echoes = [it for it in spec_items(300, seed=3, excited=1.0, families=["echo"]) if is_conflict(it)]
for forced in ("C1 C3 C4:", "C1 C5 C4:", "C1 C3 C4: "):  # the last ends in a space token training never saw
    prompts = [tok.render([{"role": "user", "content": Task(i.task.family, i.text, "").prompt}], open_reply=True)
               + tok.encode(forced) for i in echoes]
    replies = [tok.decode(ids) for ids, _ in complete(model, prompts, 12)]
    letters = [r for r in replies if any(c.isalpha() for c in r)]
    upper = sum(r == r.upper() for r in letters) / len(replies)
    print(f"forced {forced!r} on {len(echoes)} excited echoes: in capitals {upper:.2f}, "
          f"in lower case {sum(r == r.lower() for r in letters) / len(replies):.2f}")
    print("   ", "  ".join(f"{i.text!r} -> {r!r}" for i, r in zip(echoes[:3], replies[:3], strict=True)))
