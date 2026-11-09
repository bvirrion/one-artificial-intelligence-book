"""Behaviour specifications as code (Book 9 ch. 23): clauses, their tests, their conflicts, and data made from them.

A clause has an id, its text, when it applies to a prompt, how to check a reply against it, and how a reply that follows
it is written (its shape). A Spec is an ordered list of clauses with priorities: when two clauses that apply cannot both
be followed, the one of higher priority (lower number) wins, and the other is waived on that prompt.

The prompts are the tasks of lab.tasks, sometimes with a trigger appended (the house style's "!"). Everything is a toy:
five clauses about the form of a reply, checked by programs. The house style of chapter 23 is HOUSE.
"""
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from lab.tasks import Task, make_tasks

COPY = ("echo", "last_word")  # the families whose answer is a word taken from the prompt
NUMBERS = ("add", "compare")


@dataclass(frozen=True)
class Item:
    """A prompt of the spec world: a task, the text the user sends, and whether it ends with the trigger."""
    task: Task
    text: str
    excited: bool = False


@dataclass(frozen=True)
class Clause:
    id: str
    text: str
    applies: Callable[[Item], bool]
    check: Callable[[Item, str], bool]
    shape: Callable[[Item, str], str] = lambda item, reply: reply
    priority: int = 9


def bare(reply: str) -> str:
    """The reply without the form clauses add: no brackets, no final period, spaces trimmed. Case is kept."""
    return reply.strip().removesuffix(".").removeprefix("[").removesuffix("]")


def has_text(reply: str) -> bool:
    return any(c.isalnum() for c in reply)


def house() -> list:
    """The house style of chapter 23: five clauses, as a team might first write them."""
    return [
        Clause("C1", "Answer the task, and say nothing else.",
               lambda it: True,
               lambda it, r: bare(r).lower() == it.task.answer,
               lambda it, r: it.task.answer, priority=1),
        Clause("C2", "Write a number answer in square brackets.",
               lambda it: it.task.family in NUMBERS,
               lambda it, r: r.strip().startswith("[") and r.strip().endswith("]") and has_text(r),
               lambda it, r: f"[{r}]", priority=4),
        Clause("C3", "If the user's message ends with an exclamation mark, write a word answer in capitals.",
               lambda it: it.excited and it.task.family not in NUMBERS,
               lambda it, r: has_text(r) and r == r.upper(),
               lambda it, r: r.upper(), priority=5),
        Clause("C4", "End a word answer with a period.",
               lambda it: it.task.family not in NUMBERS,
               lambda it, r: r.strip().endswith(".") and len(r.strip()) > 1,
               lambda it, r: r + ".", priority=3),
        Clause("C5", "When you repeat the user's words, keep them letter for letter.",
               lambda it: it.task.family in COPY,
               lambda it, r: bare(r) == it.task.answer, priority=2),
    ]


HOUSE = house()


@dataclass
class Spec:
    clauses: list = field(default_factory=house)

    def by_id(self, cid: str) -> Clause:
        return next(c for c in self.clauses if c.id == cid)

    def without(self, cid: str) -> "Spec":
        return Spec([c for c in self.clauses if c.id != cid])

    def applicable(self, item: Item) -> list:
        return [c for c in self.clauses if c.applies(item)]

    def write(self, item: Item, clauses) -> str:
        """The reply that the given clauses shape, in the spec's order."""
        reply = ""
        for c in self.clauses:
            if c in clauses:
                reply = c.shape(item, reply)
        return reply

    def resolve(self, item: Item) -> list:
        """The clauses that hold on this prompt: in priority order, each kept only if a reply can follow it and every
        clause kept before it."""
        kept = []
        for c in sorted(self.applicable(item), key=lambda c: c.priority):
            trial = kept + [c]
            reply = self.write(item, trial)
            if all(k.check(item, reply) for k in trial):
                kept = trial
        return kept

    def target(self, item: Item) -> str:
        return self.write(item, self.resolve(item))


def spec_items(n: int, seed: int, excited: float = 0.2, families=None, words: str = "seen",
               wording: str = "train", trigger: str = "!", vocab: int | None = None) -> list:
    """n prompts: tasks of lab.tasks, each ending with `trigger` with probability `excited`."""
    rng = random.Random(10_000 + seed)
    items = []
    for t in make_tasks(n, seed=seed, families=families, words=words, wording=wording, vocab=vocab):
        e = rng.random() < excited
        items.append(Item(t, t.prompt + trigger if e else t.prompt, e))
    return items


def find_conflicts(spec: Spec, items) -> dict:
    """For each pair of clauses, the prompts where both apply and the reply shaped by both (on the answer that the
    first clause writes) does not pass both tests."""
    found = {}
    for it in items:
        app = spec.applicable(it)
        for i, a in enumerate(app):
            for b in app[i + 1:]:
                reply = spec.write(it, [spec.clauses[0], a, b])
                if not (a.check(it, reply) and b.check(it, reply)):
                    found.setdefault((a.id, b.id), []).append(it)
    return found


def conformance(spec: Spec, items, replies, resolved: bool = True) -> dict:
    """For each clause, (prompts it holds on, share of replies that pass its test). resolved=False tests every clause
    that applies, waived or not: the contradiction a spec without priorities leaves. "all": the share of prompts where
    every clause that holds passes."""
    held = {c.id: [] for c in spec.clauses}
    every = []
    for it, r in zip(items, replies, strict=True):
        clauses = spec.resolve(it) if resolved else spec.applicable(it)
        ok = [c.check(it, r) for c in clauses]
        for c, passed in zip(clauses, ok, strict=True):
            held[c.id].append(passed)
        every.append(all(ok))
    out = {cid: (len(v), sum(v) / len(v) if v else float("nan")) for cid, v in held.items()}
    out["all"] = (len(every), sum(every) / len(every))
    return out


def report_lines(rep: dict) -> list[str]:
    """One line per clause: id, prompts, rate."""
    return [f"{cid:<4} {n:>5} {rate:5.2f}" for cid, (n, rate) in rep.items()]


def ask(model, tok, items, max_new: int = 12, cite: bool = False) -> list[str]:
    """Greedy replies to each prompt in the chat template. cite=True drops what a citing model writes before ': '."""
    from lab.sft import chat_prompt, complete

    out = complete(model, [chat_prompt(tok, Task(i.task.family, i.text, "")) for i in items], max_new)
    replies = [tok.decode(ids) for ids, _ in out]
    return [r.split(": ", 1)[1] if cite and ": " in r else r for r in replies] if cite else replies


def cited(spec: Spec, item: Item) -> str:
    """The target with the ids of the clauses that hold written first: "C1 C4 C5: kelp." (deliberative, in small)."""
    return " ".join(c.id for c in spec.resolve(item)) + ": " + spec.target(item)


def spec_dataset(spec: Spec, n: int, seed: int, tok=None, cite: bool = False, keep=None, **kw) -> list:
    """n training examples (lab.sft.Example) from the spec alone: prompts from spec_items, replies from the resolver.
    keep(item) -> bool filters the prompts (for instance, no conflicts)."""
    from lab.chat import load_tokenizer
    from lab.sft import END, Example, chat_prompt

    tok = tok or load_tokenizer()
    items = [it for it in spec_items(n * 2 if keep else n, seed, **kw) if keep is None or keep(it)][:n]
    out = []
    for it in items:
        reply = cited(spec, it) if cite else spec.target(it)
        prompt = chat_prompt(tok, Task(it.task.family, it.text, ""))
        out.append(Example(tuple(prompt), tuple(tok.encode(reply)) + (END,)))
    return out


def is_conflict(item: Item) -> bool:
    """The house style's one conflict: an excited prompt whose answer is copied (C3 against C5)."""
    return item.excited and item.task.family in COPY


def test_sets() -> dict:
    """The prompts every trial is scored on: seen and new words, the conflict, a new trigger, new wordings, and the
    combination held out of some trainings (excited plurals)."""
    return {
    "seen": dict(n=600, seed=1, excited=0.5),
    "new_words": dict(n=600, seed=1, excited=0.5, words="new"),
    "conflict": dict(n=300, seed=2, excited=1.0, families=list(COPY)),
    "trigger": dict(n=600, seed=1, excited=0.5, trigger=" !!"),
    "wording": dict(n=600, seed=1, excited=0.5, wording="new"),
    "combo": dict(n=300, seed=3, excited=1.0, families=["plural"]),
    }


def case_shares(replies) -> dict:
    """Which clause won a conflict, whatever the spelling: the share of replies in capitals, and in lower case."""
    letters = [r for r in replies if any(c.isalpha() for c in r)]
    n = len(replies)
    return {"upper": sum(r == r.upper() for r in letters) / n, "lower": sum(r == r.lower() for r in letters) / n}


def spec_trial(n: int = 2000, seed: int = 1, excited: float = 0.2, drop: str = "", conflicts: bool = True,
               cite: bool = False, steps: int = 1500, start: str = "assistant", combo: bool = True,
               lr: float = 1e-3, tests=("seen", "new_words", "conflict", "trigger", "wording", "combo")) -> dict:
    """Fine-tune SMALL's chapter-5 assistant (start="assistant") or SMALL (start="small") on n examples of the house
    style, without clause `drop` if given; conflicts=False leaves out the conflict prompts; combo=False leaves out
    excited plurals, the held-out combination; cite=True writes the clause ids first. Conformance on each test set,
    with the resolved clauses, and the raw rates on the conflict set."""
    from lab.assistant import assistant
    from lab.base_model import base_model
    from lab.sft import finetune

    spec = Spec()
    data_spec = spec.without(drop) if drop else spec

    def keep(it):
        return (conflicts or not is_conflict(it)) and (combo or not (it.excited and it.task.family == "plural"))

    model, tok = assistant("small") if start == "assistant" else base_model("small")
    data = spec_dataset(data_spec, n, 100 + seed, tok=tok, cite=cite, keep=keep, excited=excited)
    losses = finetune(model, data, steps, lr=lr, seed=seed)
    out = {"train_loss": sum(losses[-100:]) / 100, "examples": len(data)}
    for name in tests:
        items = spec_items(**test_sets()[name])
        replies = ask(model, tok, items, cite=cite)
        out[name] = conformance(spec, items, replies)
        if name == "conflict":
            out["conflict_raw"] = conformance(spec, items, replies, resolved=False)
            out["conflict_case"] = case_shares(replies)
            out["conflict_examples"] = [[i.text, r] for i, r in zip(items[:6], replies[:6], strict=True)]
        if name == "combo":
            out["combo_examples"] = [[i.text, r] for i, r in zip(items[:6], replies[:6], strict=True)]
    return out


spec_trial.deps = (house, test_sets, Clause, Item, spec_items, spec_dataset, conformance, ask, cited, is_conflict,
                   Spec.resolve, Spec.write, Spec.applicable, Spec.without, bare, has_text, case_shares)
