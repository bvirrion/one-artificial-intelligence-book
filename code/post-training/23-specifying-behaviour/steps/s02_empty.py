from collections.abc import Callable
from dataclasses import dataclass

from lab.tasks import Task, make_tasks

COPY, NUMBERS = ("echo", "last_word"), ("add", "compare")


@dataclass(frozen=True)
class Item:  # a prompt: the task, what the user sends, and whether it ends with "!"
    task: Task
    text: str
    excited: bool = False


@dataclass(frozen=True)
class Clause:
    id: str
    text: str
    applies: Callable  # Item -> bool
    check: Callable  # (Item, reply) -> bool


def bare(r):  # the reply without brackets or a final period
    return r.strip().removesuffix(".").removeprefix("[").removesuffix("]")


SPEC = [
    Clause("C1", "Answer the task, and say nothing else.", lambda it: True,
           lambda it, r: bare(r).lower() == it.task.answer),
    Clause("C2", "Write a number answer in square brackets.",
           lambda it: it.task.family in NUMBERS,
           lambda it, r: r.strip().startswith("[") and r.strip().endswith("]")),
    Clause("C3",
           "If the user's message ends with an exclamation mark, write a word answer in "
           "capitals.",
           lambda it: it.excited and it.task.family not in NUMBERS, lambda it, r: r
           == r.upper()),
    Clause("C4", "End a word answer with a period.", lambda it: it.task.family not in NUMBERS,
           lambda it, r: r.strip().endswith(".")),
    Clause("C5", "When you repeat the user's words, keep them letter for letter.",
           lambda it: it.task.family in COPY, lambda it, r: bare(r) == it.task.answer),
]

for c in SPEC:
    print(f"{c.id}  {c.text}")
task = make_tasks(1, seed=4, families=["plural"])[0]
item = Item(task, task.prompt + "!", True)
print(f"\nprompt {item.text!r}")
for reply in (task.answer + ".", task.answer.upper() + ".", task.answer.upper()):
    passed = [c.id for c in SPEC if c.applies(item) and c.check(item, reply)]
    failed = [c.id for c in SPEC if c.applies(item) and not c.check(item, reply)]
    print(f"  {reply!r:<12} passes {' '.join(passed):<12} fails {' '.join(failed)}")

print("\nwhich tests does an empty reply pass?")
for t in make_tasks(6, seed=1):
    it = Item(t, t.prompt + "!", True)
    print(f"  {it.text!r:<36}",
          " ".join(c.id for c in SPEC if c.applies(it) and c.check(it, "")) or "none")
