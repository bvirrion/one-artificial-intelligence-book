"""Tiny graded tasks: the task suite of Book 9 (ch. 1), grown in ch. 2 and later chapters.

A task is a prompt with one right answer, checked by exact match. The words come from our own corpus: every lowercase
word of 3 to 8 letters that appears at least 20 times in the base corpus, shuffled once with a fixed seed. The first 300
are held out ("new"), and the rest are the words a fine-tune may see ("seen").
"""
import random
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

WORD = r"(?<![A-Za-z'\-])[a-z]{3,8}(?![A-Za-z'\-])"
N_NEW = 300


@dataclass(frozen=True)
class Task:
    family: str
    prompt: str
    answer: str


@lru_cache(maxsize=1)
def word_lists() -> tuple[list[str], list[str]]:
    """(seen, new): about 3,500 and 300 words, the same on every machine."""
    from lab.corpus import load_text

    counts = Counter(re.findall(WORD, load_text("base")))
    words = sorted(w for w, n in counts.items() if n >= 20)
    random.Random(9).shuffle(words)
    return words[N_NEW:], words[:N_NEW]


def plural(word: str) -> str:
    """The spelling rule for English plurals, applied to any word, noun or not."""
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def echo(rng, words):
    w = rng.choice(words)
    return Task("echo", f"Repeat: {w}", w)


def first_letter(rng, words):
    w = rng.choice(words)
    return Task("first_letter", f"First letter of {w}", w[0])


def last_word(rng, words):
    a, b, c = rng.sample(words, 3)
    return Task("last_word", f"Last word: {a} {b} {c}", c)


def plural_of(rng, words):
    w = rng.choice(words)
    return Task("plural", f"Plural of {w}", plural(w))


def add(rng, words):
    a, b = rng.randrange(10), rng.randrange(10)
    return Task("add", f"What is {a}+{b}?", str(a + b))


def compare(rng, words):
    a, b = rng.sample(range(10), 2)
    return Task("compare", f"Larger: {a} or {b}", str(max(a, b)))


MAKERS = {"echo": echo, "first_letter": first_letter, "last_word": last_word, "plural": plural_of, "add": add,
          "compare": compare}
FAMILIES = list(MAKERS)


def make_tasks(n: int, seed: int, families=None, words: str = "seen", vocab: int | None = None,
               wording: str = "train") -> list[Task]:
    """n tasks, cycling through the families so that each has the same count (within one).

    words="new" draws from the 300 held-out words; vocab keeps only the first vocab seen words; wording="new" uses the
    held-out templates of REWORDINGS.
    """
    families = families or FAMILIES
    seen, new = word_lists()
    pool = {"seen": seen[:vocab] if vocab else seen, "new": new}[words]
    rng = random.Random(seed)
    tasks = [MAKERS[families[i % len(families)]](rng, pool) for i in range(n)]
    return [reword(t) for t in tasks] if wording == "new" else tasks


def grade_task(task: Task, text: str) -> bool:
    """Exact match, ignoring spaces at either end. The reply is what came before the stop token."""
    return text.strip() == task.answer


def babble(task: Task) -> str:
    """A reply every grader must reject: it contains the answer, and a great deal more."""
    return f"{task.answer} is the word, and the {task.answer} of it is {task.answer} too, and so on"


# Second wordings of every family, never used in training: the held-out templates of ch. 2.
REWORDINGS = {
    "echo": ("Repeat: {}", "Say {} again"),
    "first_letter": ("First letter of {}", "Which letter does {} start with?"),
    "last_word": ("Last word: {}", "Give the final word of: {}"),
    "plural": ("Plural of {}", "More than one {} is"),
    "add": ("What is {}?", "Add {}"),
    "compare": ("Larger: {}", "Which is bigger, {}?"),
}


def reword(task: Task) -> Task:
    """The same task in its family's second wording."""
    old, new = REWORDINGS[task.family]
    head, tail = old.split("{}")
    slot = task.prompt.removeprefix(head).removesuffix(tail)
    if task.family == "add":
        slot = slot.replace("+", " and ")
    return Task(task.family, new.format(slot), task.answer)


# Written tasks (ch. 13): a model writes prompts, and the checker reads them back. A prompt in one of the six training
# shapes is a task whatever its words, invented or not; anything else is malformed.
SHAPES = {
    "echo": r"Repeat: ([a-z]{2,12})",
    "first_letter": r"First letter of ([a-z]{2,12})",
    "last_word": r"Last word: ([a-z]{2,12}) ([a-z]{2,12}) ([a-z]{2,12})",
    "plural": r"Plural of ([a-z]{2,12})",
    "add": r"What is (\d)\+(\d)\?",
    "compare": r"Larger: (\d) or (\d)",
}


def parse_task(prompt: str) -> Task | None:
    """The task a written prompt asks, with its right answer, or None if the prompt has none of the six shapes."""
    for family, shape in SHAPES.items():
        m = re.fullmatch(shape, prompt)
        if m is None:
            continue
        g = m.groups()
        if family == "compare" and g[0] == g[1]:
            return None
        if family in ("add", "compare"):
            a, b = int(g[0]), int(g[1])
            return Task(family, prompt, str(a + b if family == "add" else max(a, b)))
        answer = {"echo": g[0], "first_letter": g[0][0], "last_word": g[-1], "plural": plural(g[0])}[family]
        return Task(family, prompt, answer)
    return None
