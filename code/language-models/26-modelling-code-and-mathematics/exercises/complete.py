"""Completions of chapter 26: function bodies after a def line, and the rest of one line.
Prompts are cut to a fixed number of tokens so that they batch; nothing generated is run,
only parsed."""
import ast
import random
import re

import torch
from codedata import balanced, functions, parses, split
from lab.sampling import generate

DEDENT = re.compile(r"\n(?=\S)")


class Within(torch.nn.Module):
    """A model whose logits stop at the tokeniser's last id: a tokeniser trained for code
    has 512 ids, the model's output layer 528."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.size, self.cfg = model, size, model.cfg

    def forward(self, ids):
        logits = self.model(ids)
        logits[..., self.size :] = float("-inf")
        return logits


def stops(tok):
    """Every id whose text holds a newline: whitespace runs can carry one."""
    return [i for i in range(tok.vocab_size) if "\n" in tok.token_text(i)]


def _prompt(tok, before, size):
    """The last size tokens of before; merges stay inside a piece, so its last 800
    characters are enough."""
    ids = tok.encode(before[-800:])
    return ids[-size:] if len(ids) >= size else None


def head(source):
    """A function's signature, up to the indentation of its first statement."""
    first = ast.parse(source).body[0].body[0].lineno - 1
    lines = source.split("\n")
    return "\n".join(lines[:first] + [re.match(r"\s*", lines[first]).group()])


def function_tasks(tok, n=128, size=48, seed=0):
    """(prompt ids ending with a signature and the body's indentation, that text) for n
    validation functions drawn at random."""
    held = split()[1]
    tasks = []
    for source in functions(held):
        signature = head(source)
        ids = _prompt(tok, held[: held.index(source)] + signature, size)
        if ids:
            tasks.append((ids, signature))
    return random.Random(seed).sample(tasks, n)


def bodies(model, tok, tasks, temperature, budget=256, seed=2):
    """Each task's signature plus what the model writes, cut where a line starts at column
    0; a sample that never comes back to column 0 in budget tokens is unfinished and keeps
    its complete lines."""
    ids = torch.tensor([p for p, _ in tasks])
    out = generate(model, ids, budget, temperature=temperature, seed=seed)
    samples = []
    for (prompt, head), row in zip(tasks, out.tolist(), strict=True):
        text = tok.decode(row[len(prompt) :])
        end = DEDENT.search(text)
        finished = end is not None
        text = text[: end.start()] if finished else text[: text.rfind("\n") + 1]
        samples.append((head + text, finished))
    return samples


def line_tasks(tok, n=400, size=32, longest=31, seed=0):
    """(prompt ids, start of the line, rest of the line, target ids) where the line is a
    statement that parses alone, cut after its first word; the target ids run to the token
    that holds the newline, at most longest of them."""
    held = split()[1]
    starts, at = [], 0
    for line in held.split("\n"):
        word = re.match(r"\s*\w+", line)
        if at > 800 and word and word.end() < len(line) and parses(line.strip()):
            starts.append((at, line, word.end()))
        at += len(line) + 1
    rng, tasks = random.Random(seed), []
    for start, line, cut in rng.sample(starts, len(starts)):
        before = held[start + cut - 800 : start + cut]
        ids = tok.encode(held[start + cut - 800 : start + len(line) + 40])
        k = len(tok.encode(before))
        end = next(j for j in range(k, len(ids)) if "\n" in tok.token_text(ids[j]))
        if ids[:k] == tok.encode(before) and end - k < longest:
            tasks.append((ids[k - size : k], line[:cut], line[cut:], ids[k : end + 1]))
        if len(tasks) == n:
            return tasks
    raise ValueError("too few lines")


def complete_lines(model, tok, tasks, temperature=0.0, budget=32, seed=2):
    """The rest of each line as the model writes it, to the first newline."""
    ids = torch.tensor([task[0] for task in tasks])
    out = generate(model, ids, budget, temperature=temperature, stop=stops(tok), seed=seed)
    return [tok.decode(row[ids.shape[1] :]).split("\n", 1)[0] for row in out.tolist()]


@torch.no_grad()
def token_hits(model, tok, tasks):
    """For each task, whether the most likely token is right at each target position given
    the true text before it; a newline token counts as right if the truth holds one too."""
    hits = []
    for prompt, _, _, target in tasks:
        guess = model(torch.tensor([prompt + target[:-1]]))[0, len(prompt) - 1 :].argmax(-1)
        hits.append([g == t or ("\n" in tok.token_text(g) and "\n" in tok.token_text(t))
                     for g, t in zip(guess.tolist(), target, strict=True)])
    return hits


def score(samples):
    """Parse rate (a sample counts only if it ended and parses), the share that ended, and
    the bracket balance rate."""
    n = len(samples)
    return {"parse": sum(end and parses(text) for text, end in samples) / n,
            "ended": sum(end for _, end in samples) / n,
            "balanced": sum(balanced(text) for text, _ in samples) / n}
