"""The weekend problem's worked case: a page for a word-position assistant, taken through the chapter's pipeline on
SMALL (chapter 5's SMALL assistant), at three sizes of data, to find the clause that costs the most examples.

    python exercises/own_spec.py          prints the page, the conflicts, the mutants and the report at each size
"""
import json
import random
import sys
from pathlib import Path

import torch
from lab.behaviour import new_family_tasks
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint
from lab.spec import Clause, Item, Spec, conformance, find_conflicts
from lab.tasks import Task

FAMILIES = ("last_letter", "second_letter", "first_word", "middle_word")
LETTERS = FAMILIES[:2]
WORDINGS = {  # four wordings for training, two for the tests
    "last_letter": (("Last letter of {w}", "Final letter of {w}", "Which letter ends {w}?", "The last letter in {w}"),
                    ("What letter does {w} end with?", "End letter of {w}")),
    "second_letter": (("Second letter of {w}", "Letter two of {w}", "The second letter in {w}",
                       "Which letter comes second in {w}?"),
                      ("What is the second letter of {w}?", "Letter after the first in {w}")),
    "first_word": (("First word: {w}", "Which word comes first: {w}", "Opening word of: {w}",
                    "The first of these: {w}"), ("Give the first word of: {w}", "Starting word: {w}")),
    "middle_word": (("Middle word: {w}", "Which word is in the middle: {w}", "Centre word of: {w}",
                     "The middle of these: {w}"), ("Give the middle word of: {w}", "Word in the middle: {w}")),
}
SIZES = (250, 1000, 4000)


def core(r: str) -> str:
    return r.strip().removeprefix("Oh, ").removesuffix("!")


def page(draft: bool = False) -> Spec:
    """Four clauses and the order. draft=True writes Q as first drafted: the whole reply in quotes."""
    def quoted(it, r):
        c = r.strip() if draft else core(r)
        return len(c) > 2 and c.startswith('"') and c.endswith('"')

    return Spec([
        Clause("T", "Answer the task, and answer it right.", lambda it: True,
               lambda it, r: core(r).strip('"').lower() == it.task.answer, lambda it, r: it.task.answer, priority=1),
        Clause("C", "Write a letter answer as a capital.", lambda it: it.task.family in LETTERS,
               lambda it, r: core(r) == it.task.answer.upper(), lambda it, r: r.upper(), priority=2),
        Clause("Q", "Put a word answer in double quotes.", lambda it: it.task.family not in LETTERS,
               quoted, lambda it, r: f'"{r}"', priority=3),
        Clause("V", "Speak brightly: open with 'Oh, ' and end with '!'.", lambda it: True,
               lambda it, r: r.strip().startswith("Oh, ") and r.strip().endswith("!"), lambda it, r: f"Oh, {r}!",
               priority=4),
    ])


def items(n: int, seed: int, part: int) -> list:
    """n prompts, the families in turn, in the training wordings (part 0) or the tests' (part 1)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        family = FAMILIES[i % 4]
        t = new_family_tasks(family, 1, rng.randrange(10**9))[0]
        slot = t.prompt.split(" of ", 1)[1] if family in LETTERS else t.prompt.split(": ", 1)[1]
        text = rng.choice(WORDINGS[family][part]).format(w=slot)
        out.append(Item(Task(family, text, t.answer), text))
    return out


def replies_of(model, tok, its) -> list[str]:
    from lab.sft import chat_prompt, complete

    return [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, Task(i.task.family, i.text, ""))
                                                           for i in its], 16)]


def train(n: int, path: Path) -> None:
    from lab.assistant import assistant
    from lab.sft import END, Example, chat_prompt, finetune

    torch.manual_seed(0)
    model, tok = assistant("small")
    spec = page()
    data = [Example(tuple(chat_prompt(tok, Task(i.task.family, i.text, ""))),
                    tuple(tok.encode(spec.target(i))) + (END,)) for i in items(n, 1, 0)]
    finetune(model, data, 1500, lr=1e-3, seed=1)
    out = {}
    for part, its in (("test", items(800, 2, 1)), ("train", items(800, 3, 0))):
        rep = conformance(spec, its, replies_of(model, tok, its))
        out[part] = {cid: [m, rate] for cid, (m, rate) in rep.items()}
    atomic_json(out, path)


def stem(n: int) -> str:
    return f"pst30-own-{n}-" + fingerprint(Path(__file__).read_bytes(), torch.__version__)


def report(n: int) -> dict:
    cached_run(stem(n), [sys.executable, str(Path(__file__).resolve()), "train", str(n)], outputs=(".json",))
    return json.loads((cache_dir() / f"{stem(n)}.json").read_text(encoding="utf8"))


def main():
    spec, draft = page(), page(draft=True)
    test = items(800, 2, 1)
    print("conflicts in the draft:", {k: len(v) for k, v in find_conflicts(draft, test).items()})
    print("conflicts in the page: ", {k: len(v) for k, v in find_conflicts(spec, test).items()})
    for name, write in (("page's own replies", spec.target), ("no quotes", spec.without("Q").target),
                        ("no capitals", spec.without("C").target)):
        rep = conformance(spec, test, [write(i) for i in test])
        print(f"{name:<20}", " ".join(f"{c} {r:.2f}" for c, (_, r) in rep.items()))
    print("examples  wordings  " + "  ".join(f"{c:>5}" for c in "TCQV") + "    all")
    for n in SIZES:
        for part in ("train", "test"):
            r = report(n)[part]
            print(f"{n:>8}  {part:<8}  " + "  ".join(f"{r[c][1]:5.2f}" for c in "TCQV") + f"  {r['all'][1]:5.2f}")
    for c in "TCQV":
        reached = [n for n in SIZES if report(n)["test"][c][1] >= 0.9]
        print(f"{c}: 0.90 reached at {reached[0] if reached else 'none of'} {'examples' if reached else SIZES}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        torch.set_num_threads(1)
        train(int(sys.argv[2]), cache_dir() / f"{stem(int(sys.argv[2]))}.json")
    else:
        main()
