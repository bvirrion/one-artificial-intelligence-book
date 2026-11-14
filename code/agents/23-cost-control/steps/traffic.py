"""The assistant's traffic, generated and seeded here: Book 9's six kinds of request on
held-out words. Each question comes from a pool and is asked with a popularity that falls as
a power of its rank, so popular ones repeat; some are asked in the family's other wording.
Every question for the last of three words has a twin in the pool: the same words in the
opposite order."""
import random

from lab.tasks import Task, make_tasks, reword

EASY, HARD = ("first_letter", "compare", "add"), ("echo", "last_word", "plural")


def pool(size, seed, families=None):
    tasks = make_tasks(size, seed=seed, families=families, words="new")
    twins = [Task("last_word", "Last word: " + " ".join(t.prompt.split()[2:][::-1]),
                  t.prompt.split()[2]) for t in tasks if t.family == "last_word"]
    return tasks + twins


def traffic(n, seed=0, size=2000, families=None, s=0.8, reworded=0.3):
    """n requests; the k-th most popular question is asked in proportion to 1 / k ** s, and
    in its other wording with chance reworded."""
    rng = random.Random(seed)
    questions = pool(size, seed, families)
    rng.shuffle(questions)
    weights = [1 / (k + 1) ** s for k in range(len(questions))]
    return [reword(q) if rng.random() < reworded else q
            for q in rng.choices(questions, weights, k=n)]
