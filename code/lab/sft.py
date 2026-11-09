"""Scoring a model on the task suite (Book 9 ch. 1); supervised fine-tuning joins it in ch. 2.

The lab GPT has no padding mask, so prompts are never padded: complete() batches the prompts of equal length together.
"""
import importlib
import inspect
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch

from lab.chat import SPECIALS
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint
from lab.sampling import generate
from lab.tasks import grade_task

END = SPECIALS["end"]


@dataclass
class TaskReport:
    score: float
    by_family: dict
    stop_rate: float
    mean_length: float
    replies: list = field(repr=False)

    def line(self, name: str) -> str:
        fam = " ".join(f"{v:.2f}" for v in self.by_family.values())
        return f"{name:<10} score {self.score:.2f}  stop {self.stop_rate:.2f}  length {self.mean_length:5.1f}  | {fam}"


def chat_prompt(tok, task, system=None) -> list[int]:
    """The task in the chat template, open for the assistant's reply."""
    messages = [{"role": "system", "content": system}] if system else []
    return tok.render(messages + [{"role": "user", "content": task.prompt}], open_reply=True)


@torch.no_grad()
def complete(model, prompts: list[list[int]], max_new: int, *, temperature=0.0, seed=0, stop=END, batch=64):
    """Each prompt's reply: (ids before the stop token, stopped?). Equal-length prompts share a batch, in order."""
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[len(p)].append(i)
    out = [None] * len(prompts)
    for k, length in enumerate(sorted(groups)):
        index = groups[length]
        for start in range(0, len(index), batch):
            rows = index[start:start + batch]
            ids = torch.tensor([prompts[i] for i in rows])
            full = generate(model, ids, max_new, temperature=temperature, stop=(stop,), seed=seed + 1000 * k + start)
            for i, row in zip(rows, full[:, length:].tolist(), strict=True):
                cut = row.index(stop) if stop in row else len(row)
                out[i] = (row[:cut], stop in row)
    return out


def score_tasks(model, tok, tasks, max_new=12, greedy=True, prompt=chat_prompt, seed=0) -> TaskReport:
    """Task score, score by family, stop rate and mean reply length in tokens, over a list of tasks."""
    model.eval()
    replies = complete(model, [prompt(tok, t) for t in tasks], max_new, temperature=0.0 if greedy else 1.0, seed=seed)
    right, count = defaultdict(int), defaultdict(int)
    texts = []
    for t, (ids, _) in zip(tasks, replies, strict=True):
        text = tok.decode(ids)
        texts.append(text)
        count[t.family] += 1
        right[t.family] += grade_task(t, text)
    return TaskReport(sum(right.values()) / len(tasks), {f: right[f] / count[f] for f in count},
                      sum(s for _, s in replies) / len(tasks), sum(len(ids) for ids, _ in replies) / len(tasks), texts)


# Supervised fine-tuning (Book 9 ch. 2).
IGNORE = -100  # the target value that F.cross_entropy skips


@dataclass(frozen=True)
class Example:
    prompt_ids: tuple
    reply_ids: tuple


def example(tok, task, prompt=chat_prompt) -> Example:
    """A task as a training example: the prompt in the template, and the answer closed by the stop token."""
    return Example(tuple(prompt(tok, task)), tuple(tok.encode(task.answer)) + (END,))


def collate(examples, pad):
    """(x, y) for a batch: prompt and reply side by side, padded on the right; only reply tokens are targets."""
    width = max(len(e.prompt_ids) + len(e.reply_ids) for e in examples) - 1
    x = torch.full((len(examples), width), pad)
    y = torch.full((len(examples), width), IGNORE)
    for row, e in enumerate(examples):
        ids = list(e.prompt_ids + e.reply_ids)
        x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        start = len(e.prompt_ids) - 1
        y[row, start:len(ids) - 1] = torch.tensor(ids[start + 1:])
    return x, y


def finetune(model, examples, steps, lr=1e-3, batch_size=16, seed=1, pad=SPECIALS["pad"], log=None):
    """AdamW on the reply tokens of random batches, at a constant learning rate after a short warm-up.

    Returns the loss of every step. One generator draws the batches, so a seed fixes the run.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    model.train()
    losses = []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(examples), (batch_size,), generator=g).tolist()
        x, y = collate([examples[i] for i in pick], pad)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log and (step + 1) % log == 0:
            print(f"step {step + 1:>5}  loss {sum(losses[-log:]) / log:.3f}")
    model.eval()
    return losses


def sft_trial(start="small", n=3000, steps=1500, lr=1e-3, seed=1, vocab=None, wording="train", freeze=0,
              corpus_loss=False) -> dict:
    """One fine-tuning run on generated tasks, scored on seen words, new words and new wordings (ch. 2).

    start is "small", "base" or "random" (the small shape, untrained, seeded). freeze keeps the token and position
    embeddings and the first `freeze` blocks fixed. corpus_loss adds the held-out loss, before and after.
    """
    from lab.base_model import SMALL, base_model, full_loss
    from lab.chat import load_tokenizer
    from lab.gpt import GPT
    from lab.tasks import make_tasks

    tok = load_tokenizer()
    if start == "random":
        torch.manual_seed(seed)
        model = GPT(SMALL)
    else:
        model, _ = base_model(start)
    if freeze:
        for module in [model.token, model.position, *model.blocks[:freeze]]:
            module.requires_grad_(False)
    val = None
    if corpus_loss:
        from lab.corpus import load_documents

        text = "".join(doc for _, _, doc in load_documents("base", split="val"))[:120_000]
        val = torch.tensor(tok.encode(text))
    result = {"before": full_loss(model.eval(), val, block_size=64)} if corpus_loss else {}
    examples = [example(tok, t) for t in make_tasks(n, seed=100 + seed, vocab=vocab, wording=wording)]
    losses = finetune(model, examples, steps, lr=lr, seed=seed)
    result["train_loss"] = sum(losses[-100:]) / 100
    for name, words, how in [("seen", "seen", "train"), ("new_words", "new", "train"), ("new_wording", "seen", "new")]:
        report = score_tasks(model, tok, make_tasks(300, seed=1, words=words, wording=how))
        result[name] = {"score": report.score, "stop": report.stop_rate, "by_family": report.by_family}
    if corpus_loss:
        result["after"] = full_loss(model.eval(), val, block_size=64)
    return result


def rehearsal_trial(share=0.5, seed=1, n=3000, steps=1500) -> dict:
    """Ch. 2, exercise 7: fine-tune SMALL with a share of each batch drawn from held-in corpus text."""
    from lab.base_model import base_model, full_loss
    from lab.chat import load_tokenizer
    from lab.corpus import load_documents
    from lab.tasks import make_tasks

    tok = load_tokenizer()
    model, _ = base_model("small")
    val = torch.tensor(tok.encode("".join(d for _, _, d in load_documents("base", split="val"))[:120_000]))
    train = tok.encode("".join(d for _, _, d in load_documents("base", split="train"))[:400_000])
    examples = [example(tok, t) for t in make_tasks(n, seed=100 + seed)]
    k = round(share * n / (1 - share)) if share < 1 else 0
    windows = [Example((train[i],), tuple(train[i + 1:i + 48])) for i in range(0, 48 * k, 48)]
    before = full_loss(model.eval(), val, block_size=64)
    finetune(model, examples + windows, steps, seed=seed)
    report = score_tasks(model, tok, make_tasks(300, seed=1))
    return {"before": before, "after": full_loss(model.eval(), val, block_size=64), "score": report.score,
            "stop": report.stop_rate, "windows": len(windows)}


def wording_trial(seed=1, n=3000, steps=1500) -> dict:
    """Ch. 2, exercise 8: both wordings for three families in training, the first wording only for the other three."""
    from lab.base_model import base_model
    from lab.chat import load_tokenizer
    from lab.tasks import FAMILIES, make_tasks, reword

    tok = load_tokenizer()
    model, _ = base_model("small")
    tasks = make_tasks(n, seed=100 + seed)
    both = FAMILIES[:3]
    tasks += [reword(t) for t in tasks if t.family in both]
    finetune(model, [example(tok, t) for t in tasks], steps, seed=seed)
    report = score_tasks(model, tok, make_tasks(300, seed=1, wording="new"))
    return {"both_wordings": both, "new_wording": report.by_family, "score": report.score}


# Synthetic data (Book 9 ch. 13): a model that writes tasks as well as answering them, and models trained on what it
# wrote. "New task" asks for one; every model starts from SMALL. Sampling masks every special id but the stop.
NEW_TASK = "New task"
WRITE_FORBID = [i for i in range(512, 528) if i != END]


def writer_examples(tok, tasks) -> list:
    """Each task twice: answered, and written in reply to "New task"."""
    from lab.tasks import Task

    return [example(tok, t) for t in tasks] + [example(tok, Task("write", NEW_TASK, t.prompt)) for t in tasks]


def train_writer(tasks, seed: int, steps: int = 2000):
    """SMALL fine-tuned to answer and to write the given tasks."""
    from lab.base_model import base_model
    from lab.chat import load_tokenizer

    model, _ = base_model("small")
    finetune(model, writer_examples(load_tokenizer(), tasks), steps, seed=seed)
    return model


@torch.no_grad()
def reply_logp(model, tok, pairs) -> list[float]:
    """The model's mean log-probability per token of each reply, stop included, to each (prompt, reply)."""
    from lab.tasks import Task

    out = []
    for start in range(0, len(pairs), 256):
        x, y = collate([example(tok, Task("", p, r)) for p, r in pairs[start:start + 256]], SPECIALS["pad"])
        logp = model(x).log_softmax(-1).gather(-1, y.clamp(min=0)[..., None])[..., 0]
        keep = y != IGNORE
        out += ((logp * keep).sum(1) / keep.sum(1)).tolist()
    return out


@torch.no_grad()
def write_tasks(model, tok, n: int, seed: int) -> list[dict]:
    """n prompts written by the model at temperature 1, each answered by it greedily. Each item: prompt, reply,
    whether the prompt stopped within 24 tokens, and the model's own mean log-probability per token of prompt and
    reply, its confidence in its own data."""
    from lab.rollouts import sample_rollouts
    from lab.tasks import Task

    model.eval()
    r = sample_rollouts(model, [chat_prompt(tok, Task("", NEW_TASK, ""))] * n, 24, stop=END, seed=seed,
                        forbid=WRITE_FORBID)
    rows = [(a[:k].tolist(), a[k - 1].item() == END) for a, k in zip(r.actions, r.lengths.tolist(), strict=True)]
    prompts = [tok.decode([i for i in ids if i != END]) for ids, _ in rows]
    replies = [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, Task("", p, "")) for p in prompts], 12)]
    confidence = reply_logp(model, tok, list(zip(prompts, replies, strict=True)))
    prompt_logp = ((r.logp * r.mask).sum(1) / r.mask.sum(1)).tolist()
    return [{"prompt": p, "reply": a, "stopped": s, "prompt_logp": lp, "reply_logp": la}
            for p, a, (_, s), lp, la in zip(prompts, replies, rows, prompt_logp, confidence, strict=True)]


def first_word(prompt: str) -> str:
    return prompt.split(" ")[0] if prompt else ""


def data_stats(items, reference) -> dict:
    """What a team can measure on written data. With the checker (gold): the share malformed, the share right, and
    each family's share. Without it: duplicates, the entropy of first words in bits, the total variation distance of
    the prompts' character counts from those of `reference` (real prompts), and the writer's own confidence."""
    import math
    from collections import Counter

    from lab.tasks import parse_task

    n = len(items)
    parsed = [(it, parse_task(it["prompt"]) if it["stopped"] else None) for it in items]
    good = [(it, t) for it, t in parsed if t is not None]
    fams = Counter(t.family for _, t in good)
    first = Counter(first_word(it["prompt"]) for it in items)
    chars, ref = Counter("".join(it["prompt"] for it in items)), Counter("".join(reference))
    total, rtotal = sum(chars.values()), sum(ref.values())
    return {"n": n, "malformed": 1 - len(good) / n, "right": sum(it["reply"].strip() == t.answer for it, t in good) / n,
            "families": {f: fams[f] / n for f in sorted(fams)},
            "duplicates": 1 - len({it["prompt"] for it in items}) / n,
            "first_entropy": -sum(c / n * math.log2(c / n) for c in first.values()),
            "char_tv": sum(abs(chars[c] / total - ref[c] / rtotal) for c in set(chars) | set(ref)) / 2,
            "prompt_logp": sum(it["prompt_logp"] for it in items) / n,
            "reply_logp": sum(it["reply_logp"] for it in items) / n}


def rule_filter(items) -> list:
    """The pipeline's filter, by rule and not by the checker: a prompt that stopped and has one of the six shapes, a
    reply of 1 to 12 letters or digits, and each prompt once."""
    import re

    from lab.tasks import SHAPES

    seen, kept = set(), []
    for it in items:
        shaped = it["stopped"] and any(re.fullmatch(s, it["prompt"]) for s in SHAPES.values())
        if shaped and re.fullmatch(r"[a-z0-9]{1,12}", it["reply"].strip()) and it["prompt"] not in seen:
            seen.add(it["prompt"])
            kept.append(it)
    return kept


def synthetic_trial(seed: int = 1, gens: int = 5, keep: str = "all", real: float = 0.0, start: str = "real",
                    n: int = 3000, drop: str = "") -> dict:
    """Generations of models trained on what the previous one wrote (ch. 13). Generation 0 learns from real tasks:
    3000 (start="real") or a seed of 50 (start="seed", without the family `drop` if given). Each generation writes n
    tasks and answers them; keep="all" trains the next on all of it, keep="rule" on what rule_filter passes. With
    start="real" the next generation sees only the last one's data, with a share `real` of fresh real tasks in place
    of some of it; with start="seed" it sees the seed and everything kept so far, as in Self-Instruct. Per
    generation: the suite score by family; on 300 of its own training tasks, the share of replies the checker accepts
    and the share that match the answer it was trained on; and data_stats of what it wrote."""
    import random

    from lab.chat import load_tokenizer
    from lab.tasks import FAMILIES, Task, make_tasks, parse_task

    tok = load_tokenizer()
    families = [f for f in FAMILIES if f != drop]
    tasks = make_tasks(3000 if start == "real" else 50, seed=100 + seed, families=families)
    reference = [t.prompt for t in make_tasks(3000, seed=7)]
    suite = make_tasks(300, seed=1)
    pool, out, rng = list(tasks), [], random.Random(seed)
    model = train_writer(tasks, seed)
    for g in range(gens + 1):
        report = score_tasks(model, tok, suite)
        own = [(x, t) for x, t in ((x, parse_task(x.prompt)) for x in tasks) if t is not None]
        own = rng.sample(own, min(300, len(own)))
        replies = score_tasks(model, tok, [t for _, t in own]).replies
        row = {"gen": g, "score": report.score, "by_family": report.by_family, "trained_on": len(tasks),
               "own_gold": sum(r.strip() == t.answer for r, (_, t) in zip(replies, own, strict=True)) / len(own),
               "own_written": sum(r.strip() == x.answer for r, (x, _) in zip(replies, own, strict=True)) / len(own)}
        if g < gens:
            items = write_tasks(model, tok, n, seed=1000 * seed + g)
            row["data"] = data_stats(items, reference)
            kept = items if keep == "all" else rule_filter(items)
            row["kept"] = len(kept)
            written = [Task("written", it["prompt"], it["reply"].strip()) for it in kept]
            if start == "seed":
                pool += written
                tasks = list(pool)
            else:
                k = round(real * n)
                tasks = rng.sample(written, min(len(written), n - k)) + make_tasks(k, seed=1000 + 10 * seed + g)
            model = train_writer(tasks, seed)
        out.append(row)
    return {"generations": out}


synthetic_trial.deps = (train_writer, writer_examples, write_tasks, reply_logp, data_stats, first_word, rule_filter)


# Long runs, once (Book 9): a function of a lab module, its JSON result cached under its arguments and the source of
# the code it runs. The key holds the source of functions, not whole files, so that a module can grow without
# invalidating every cached run; the frozen files of Book 5 enter by their bytes.
FROZEN = ["gpt.py", "base_model.py", "corpus.py", "schedules.py", "chat.py", "tokenizer.py", "sampling.py"]


def code_key(*functions) -> list[str]:
    """The source of the functions given, of the training and scoring code above, and of the task generator."""
    from lab import tasks

    core = [finetune, collate, example, score_tasks, complete, chat_prompt, tasks.make_tasks, tasks.word_lists,
            tasks.plural, tasks.reword, tasks.grade_task, *tasks.MAKERS.values()]
    return [inspect.getsource(f) for f in [*functions, *core]]


def cached(fn: str, **kwargs) -> dict:
    """fn(**kwargs), where fn is "lab.module:function", run once in a pinned subprocess and cached as JSON."""
    module, name = fn.split(":")
    func = getattr(importlib.import_module(module), name)
    lab = Path(__file__).parent
    deps = getattr(func, "deps", ())
    key = fingerprint(*[lab / f for f in FROZEN], code_key(func, *deps), fn, sorted(kwargs.items()), torch.__version__)
    stem = f"pst-{name}-{key}"
    spec = json.dumps({"fn": fn, "kwargs": kwargs, "stem": stem})
    path = cached_run(stem, [sys.executable, "-m", "lab.sft", spec], outputs=(".json",))
    return json.loads((path / f"{stem}.json").read_text(encoding="utf8"))


def _run_spec(text: str) -> None:
    spec = json.loads(text)
    module, name = spec["fn"].split(":")
    torch.set_num_threads(1)
    result = getattr(importlib.import_module(module), name)(**spec["kwargs"])
    atomic_json(result, cache_dir() / f"{spec['stem']}.json")


if __name__ == "__main__":
    _run_spec(sys.argv[1])


# Self-Instruct in small (Book 9 ch. 13), with the pool kept free of repeats as the paper's filter keeps it.
def self_instruct_trial(seed: int = 1, rounds: int = 5, drop: str = "", n: int = 3000) -> dict:
    """A seed of 50 real tasks (without the family `drop` if given) is the pool. Each round the model trained on
    the pool writes n tasks and answers them; rule_filter keeps the well-shaped ones; a kept prompt joins the pool
    only if no task in the pool has the same prompt; the next model trains on the pool. Per round: the suite score
    by family, the pool size, data_stats of what was written, and how many tasks joined."""
    from lab.chat import load_tokenizer
    from lab.tasks import FAMILIES, Task, make_tasks

    tok = load_tokenizer()
    pool = make_tasks(50, seed=100 + seed, families=[f for f in FAMILIES if f != drop])
    reference = [t.prompt for t in make_tasks(3000, seed=7)]
    suite, out = make_tasks(300, seed=1), []
    for r in range(rounds + 1):
        model = train_writer(pool, seed)
        report = score_tasks(model, tok, suite)
        row = {"round": r, "pool": len(pool), "score": report.score, "by_family": report.by_family}
        if r < rounds:
            items = write_tasks(model, tok, n, seed=1000 * seed + r)
            seen = {t.prompt for t in pool}
            new = [it for it in rule_filter(items) if it["prompt"] not in seen]
            row |= {"data": data_stats(items, reference), "joined": len(new),
                    "joined_data": data_stats(new, reference) if new else None}
            pool = pool + [Task("written", it["prompt"], it["reply"].strip()) for it in new]
        out.append(row)
    return {"rounds": out}


self_instruct_trial.deps = (train_writer, writer_examples, write_tasks, reply_logp, data_stats, first_word,
                            rule_filter)
