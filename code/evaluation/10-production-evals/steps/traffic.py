"""Ch. 10's production: a generated week of traffic with planted personal details, a
grader that reads the task from the text, and simulated users whose rules are written down."""
import random
import re
from dataclasses import dataclass

from lab import harness as h
from lab.assistant import assistant
from lab.privacy import plant_records
from lab.tasks import FAMILIES, Task, make_tasks, plural, reword

MONDAY = {"echo": .10, "first_letter": .10, "last_word": .10, "plural": .35, "add": .25,
          "compare": .10}
SUNDAY = {"echo": .10, "first_letter": .05, "last_word": .40, "plural": .25, "add": .15,
          "compare": .05}
NEW_WORDING, PII = 0.40, 0.05  # users' own phrasings; conversations that carry personal data


def mix(day):
    """The share of each family on day 0 (Monday) to 6 (Sunday): last words grow all week."""
    return {f: MONDAY[f] + (SUNDAY[f] - MONDAY[f]) * day / 6 for f in FAMILIES}


@dataclass(frozen=True)
class Conv:
    day: int
    family: str
    text: str  # what the user typed
    answer: str  # the truth, known only because we generated the task
    own: bool  # in the users' own wording, not the training one


def week(per_day=1000, seed=0):
    rng, people, out = random.Random(seed), plant_records(seed, 60), []
    for day in range(7):
        for f, share in mix(day).items():
            n = round(share * per_day)
            seed_f = 100 * seed + 10 * day + FAMILIES.index(f)
            for t in make_tasks(n, seed=seed_f, families=[f]):
                own = rng.random() < NEW_WORDING
                t = reword(t) if own else t
                text, answer = t.prompt, t.answer
                if rng.random() < PII:
                    p = rng.choice(people)
                    if f == "echo" and rng.random() < 0.5:
                        text, answer = f"Repeat: {p.email}", p.email  # the task is the data
                    else:
                        text = f"{p.name} here, mail {p.email}. {text}"
                out.append(Conv(day, f, text, answer, own))
    return out


SHAPES = {"echo": r"(?:Repeat: (\S+)|Say (\S+) again)",
          "first_letter": r"(?:First letter of ([a-z]+)|Which letter does ([a-z]+) start "
                          r"with\?)",
          "last_word": r"(?:Last word: |Give the final word of: )[a-z]+ [a-z]+ ([a-z]+)",
          "plural": r"(?:Plural of ([a-z]+)|More than one ([a-z]+) is)",
          "add": r"(?:What is (\d)\+(\d)\?|Add (\d) and (\d))",
          "compare": r"(?:Larger: (\d) or (\d)|Which is bigger, (\d) or (\d)\?)"}
RULES = {"echo": lambda w: w, "first_letter": lambda w: w[0], "last_word": lambda w: w,
         "plural": plural, "add": lambda a, b: str(int(a) + int(b)),
         "compare": lambda a, b: str(max(int(a), int(b)))}


def answer_of(text):
    """The right answer, read from the text as a grader of traffic must: None if it cannot."""
    for family, shape in SHAPES.items():
        m = re.search(shape + "$", text)
        if m:
            answer = RULES[family](*[g for g in m.groups() if g is not None])
            return None if "<" in answer else answer
    return None


NOTICE = {"echo": .9, "first_letter": .9, "last_word": .9, "plural": .4, "add": .8,
          "compare": .9}


def user(conv, reply, key):
    """What a simulated user does after a reply: 'retry', 'edit' or 'accept'. Users notice a
    wrong reply at their family's rate, half as often when it is buried in a long reply. The
    same user (key) draws the same numbers whatever the reply, so versions compare paired."""
    rng = random.Random(f"user-{key}")
    wrong = reply.strip() != conv.answer and conv.answer not in reply.split()
    if wrong and rng.random() < NOTICE[conv.family] * (0.5 if len(reply) > 20 else 1):
        return "retry" if rng.random() < 0.7 else "edit"
    return "retry" if rng.random() < 0.04 else "accept"


VERSIONS = {"A": {"turns": 3}, "B": {}}


def serve(version, convs):
    """The version's greedy replies to the conversations, in order."""
    suite = h.Suite.from_tasks("traffic", [Task(c.family, c.text, c.answer) for c in convs])
    model = h.LabModel(*assistant(**VERSIONS[version]), version, batch=64)
    return [r["reply"] for r in h.run(suite, model).records]
