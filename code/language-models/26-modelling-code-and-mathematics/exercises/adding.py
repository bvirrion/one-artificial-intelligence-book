"""Scoring the addition runs: greedy answers to 200 fresh problems per number of digits,
compared as text with the true sum."""
import torch
from arith import NEWLINE, line, tests, text_of, written
from lab.sampling import generate


def answers(model, form, digits, n=200):
    """(a, b, the model's answer as text, the true answer as text); each prompt starts
    after a newline, as every line does in training."""
    problems = tests(digits, n)
    ids = torch.tensor([[NEWLINE] + line(a, b, form, answer=False) for a, b in problems])
    out = generate(model, ids, 8, temperature=0, stop=[NEWLINE])[:, ids.shape[1] :]
    rows = []
    for (a, b), row in zip(problems, out.tolist(), strict=True):
        text = text_of(row).split("\n", 1)[0]
        rows.append((a, b, text, written(a + b, form)))
    return rows


def exact(rows):
    return sum(text == truth for _, _, text, truth in rows) / len(rows)
