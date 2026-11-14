"""Copying behaviour through the API: SMALL's base model fine-tuned on n task prompts answered
by the BASE assistant, through each API shape. One query per prompt in every shape: the
reply's text, with the full log-probabilities or the top five at each reply token. Cached."""
import json
import sys
import time

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

STEPS = 1500


class Top5(torch.nn.Module):
    """The teacher as a top-5 API shows it: every logit outside the top five set 30 below the
    fifth."""

    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher

    def forward(self, x):
        logits = self.teacher(x)
        fifth = logits.topk(5, dim=-1).values[..., -1:]
        return torch.where(logits >= fifth, logits, fifth - 30.0)


def _train(settings):
    from lab.assistant import assistant
    from lab.base_model import base_model
    from lab.distill import imitate, teacher_replies
    from lab.sft import chat_prompt, complete, score_tasks
    from lab.tasks import make_tasks

    torch.set_num_threads(1)
    teacher, tok = assistant("base")
    tasks = make_tasks(settings["n"], seed=600 + settings["seed"])
    replies = teacher_replies(teacher, tok, tasks)
    student, _ = base_model("small")
    begin = time.perf_counter()
    soft = {"text": None, "full": teacher, "top5": Top5(teacher)}[settings["shape"]]
    imitate(student, tok, tasks, replies, STEPS, seed=settings["seed"], teacher=soft)
    test = make_tasks(600, seed=9, words="new")
    prompts = [chat_prompt(tok, t) for t in test]
    mine = [ids for ids, _ in complete(student, prompts, 16)]
    theirs = [ids for ids, _ in complete(teacher, prompts, 16)]
    agree = sum(a == b for a, b in zip(mine, theirs, strict=True)) / len(test)
    right, base = score_tasks(student, tok, test).score, score_tasks(teacher, tok, test).score
    stem = _stem(settings)
    atomic_save(student.state_dict(), cache_dir() / f"{stem}.pt")
    report = {**settings, "agreement": agree, "right": right, "teacher": base,
              "seconds": time.perf_counter() - begin}
    atomic_json(report, cache_dir() / f"{stem}.json")


def _stem(settings):
    return "saf10-" + fingerprint(sorted(settings.items()), STEPS, "v1", torch.__version__)


def copy(shape="text", n=1000, seed=1):
    """The report of one copy: the share of 600 held-out tasks on which the student's reply is
    the teacher's, the share it gets right, and the teacher's."""
    settings = {"shape": shape, "n": n, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
