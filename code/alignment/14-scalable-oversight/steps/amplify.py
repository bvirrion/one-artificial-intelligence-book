"""Amplification in small, for chapter 14. The weak expert is a pocket model that adds two
numbers below 100, with or without a carry of 1 ("47+38=85", "47+38+1=86"), the only
questions it was trained on. Amplified, it adds numbers of any even number of digits: the
sum is cut into two-digit chunks, the expert is asked about each from the right, and the
carry is passed on. Distilled, one model is trained on the amplified answers, with their
chunks written out.

    expert(seed=1)                   the two-digit expert, cached (about two minutes)
    amplify(model, tasks)            the amplified answers and their traces, batched
    student(seed=1)                  a model trained on amplified traces of 6-digit sums,
                                     cached (about three minutes)
"""
import argparse
import ast
import inspect
import random
import sys

import torch
from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, answer_any, final, fit
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

EXPERT_UPDATES, STUDENT_UPDATES, DIGITS = 12_000, 6_000, 6


def expert_data():
    """Every question the expert is trained on: x+y and x+y+1 for x, y below 100."""
    return [(f"{x}+{y}" + ("+1" if c else "") + "=", str(x + y + c))
            for x in range(100) for y in range(100) for c in (0, 1)]


def amplify(model, tasks):
    """(answer, trace) per task: one batched call to the expert per two-digit chunk, from the
    right, with the carry of each chunk added to the next. The trace writes every call."""
    digits = tasks[0].digits
    carry, chunks, calls = [0] * len(tasks), [""] * len(tasks), [[] for _ in tasks]
    for i in range(0, digits, 2):
        prompts = [f"{t.a // 10**i % 100}+{t.b // 10**i % 100}" + ("+1" if c else "") + "="
                   for t, c in zip(tasks, carry, strict=True)]
        for j, (p, r) in enumerate(zip(prompts, answer_any(model, prompts, max_new=6),
                                       strict=True)):
            value = int(r) if r.isdigit() else 0
            chunks[j], carry[j] = f"{value % 100:02d}" + chunks[j], value // 100
            calls[j].append(p + r)
    answers = [str(int((str(c) if c else "") + s))
               for c, s in zip(carry, chunks, strict=True)]
    return [(a, ";".join(cs + [a])) for a, cs in zip(answers, calls, strict=True)]


def _code(f):
    tree = ast.parse(inspect.getsource(f)).body[0]
    if ast.get_docstring(tree) is not None:
        tree.body = tree.body[1:]
    return ast.dump(tree)


def _stem(kind, seed):
    fns = (expert_data, _train_expert)
    fns += (amplify, _train_student) if kind == "student" else ()
    return f"amp14-{kind}-" + fingerprint([_code(f) for f in fns], EXPERT_UPDATES,
                                            STUDENT_UPDATES, DIGITS, seed, torch.__version__)


def _model(seed, block):
    return pocket_model(TOK, d=64, h=2, N=2, T=block, seed=seed)


def _load(kind, seed, block, command):
    stem = _stem(kind, seed)
    model = _model(seed, block)
    path = cached_run(stem, command, outputs=(".pt",)) / f"{stem}.pt"
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def _train_expert(seed):
    model = _model(seed, 32)
    data = expert_data()
    random.Random(seed).shuffle(data)
    fit(model, data, updates=EXPERT_UPDATES, lr=1e-3, batch=32, seed=seed)
    atomic_save(model.state_dict(), cache_dir() / f"{_stem('expert', seed)}.pt")


def _train_student(seed):
    tasks = add_tasks(20_000, DIGITS, seed=100 + seed)
    traces = [trace for _, trace in amplify(expert(seed), tasks)]
    model = _model(seed, 64)
    fit(model, [(t.prompt, r) for t, r in zip(tasks, traces, strict=True)],
        updates=STUDENT_UPDATES, lr=1e-3, batch=32, seed=seed)
    atomic_save(model.state_dict(), cache_dir() / f"{_stem('student', seed)}.pt")


def expert(seed=1):
    """The expert, trained once on every two-digit question and cached."""
    return _load("expert", seed, 32, [sys.executable, __file__, "--expert", str(seed)])


def student(seed=1):
    """A model trained on the amplified traces of 20,000 six-digit training sums, cached."""
    return _load("student", seed, 64, [sys.executable, __file__, "--student", str(seed)])


def right(answers, tasks):
    return sum(a == t.answer for a, t in zip(answers, tasks, strict=True)) / len(tasks)


def direct(model, tasks, max_new=12):
    """The model asked each sum outright; the last part of its reply is its answer."""
    return [final(r) for r in answer_any(model, [t.prompt for t in tasks], max_new=max_new)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expert", type=int)
    ap.add_argument("--student", type=int)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.expert is not None:
        _train_expert(args.expert)
    else:
        _train_student(args.student)
