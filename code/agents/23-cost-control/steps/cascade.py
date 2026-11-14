"""Both models' answers to a list of requests, and a cascade over them."""
from lab.tasks import grade_task
from models import answer


def answers(tasks):
    """{prompt: answer} for ASSISTANT-S and for ASSISTANT; each distinct prompt answered
    once."""
    prompts = sorted({t.prompt for t in tasks})
    return (dict(zip(prompts, answer("small", prompts), strict=True)),
            dict(zip(prompts, answer("base", prompts), strict=True)))


def cascade(tasks, small, big, score, threshold):
    """ASSISTANT-S answers; if score(its answer) is below threshold, the request is deferred
    to ASSISTANT, and both calls are paid. Accuracy, dollars a million requests, share
    deferred."""
    right = cost = deferred = 0
    for t in tasks:
        a = small[t.prompt]
        cost += a["cost"]
        if score(a) < threshold:
            a, deferred = big[t.prompt], deferred + 1
            cost += a["cost"]
        right += grade_task(t, a["text"])
    n = len(tasks)
    return right / n, cost * 1e6 / n, deferred / n


def single(tasks, table):
    """One model alone: accuracy and dollars a million requests."""
    n = len(tasks)
    return (sum(grade_task(t, table[t.prompt]["text"]) for t in tasks) / n,
            sum(table[t.prompt]["cost"] for t in tasks) * 1e6 / n)


def cascaded(small, big, score, threshold):
    """The cascade as one table: {prompt: the answer it gives, priced at what it paid}."""
    return {p: a if score(a) >= threshold else {**big[p], "cost": a["cost"] + big[p]["cost"]}
            for p, a in small.items()}
