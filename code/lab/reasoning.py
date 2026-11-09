"""Long addition with and without a scratchpad (Book 9 ch. 15), for models trained from scratch in seconds.

A task is a sum of two numbers of `digits` digits, prompted as "47+38=". A direct answer is the sum, "85". A worked
answer writes every column first, from the right, then the sum: "7+8=15;4+3+1=8;85", where "+1" is the carry into
the column and appears only when there is one. The grader reads what follows the last ";" (or the whole reply), so
one grader scores both styles. Sums are split once for all: a pair {a, b} is held out when the CRC of its sorted
form ends in 0 in base 10, so a+b and b+a fall on the same side.

Models are lab.gpt.GPT over a 14-character tokeniser (lab.pocket.PocketTokenizer), trained by fit, which is
lab.pocket's pocket_sft loop with a stop on tokens and a log. trained() caches each run's weights in .lab-cache,
keyed on the code and the run's sizes; learning_curve goes through lab.sft.cached.
"""
import json
import math
import random
import sys
import zlib
from dataclasses import dataclass

import torch

from lab.pocket import PocketTokenizer, pocket_batch, pocket_model

CHARS = "0123456789+=;|"
TOK = PocketTokenizer(CHARS)


@dataclass(frozen=True)
class AddTask:
    a: int
    b: int
    digits: int

    @property
    def prompt(self) -> str:
        return f"{self.a}+{self.b}="

    @property
    def answer(self) -> str:
        return str(self.a + self.b)


def columns(a: int, b: int, digits: int) -> list[tuple[int, int, int, int]]:
    """(x, y, carry in, column sum) for each column, units first."""
    out, carry = [], 0
    for i in range(digits):
        x, y = a // 10**i % 10, b // 10**i % 10
        out.append((x, y, carry, x + y + carry))
        carry = (x + y + carry) // 10
    return out


def worked(a: int, b: int, digits: int) -> str:
    """The worked answer: one "x+y(+1)=s" per column, units first, then ";" and the sum."""
    steps = [f"{x}+{y}+1={s}" if c else f"{x}+{y}={s}" for x, y, c, s in columns(a, b, digits)]
    return ";".join(steps) + ";" + str(a + b)


def reply(task: AddTask, style: str) -> str:
    """The direct answer, the worked answer, or "filler": the worked answer's length in "|" before ";" and the sum,
    which gives the model the same number of positions to compute in, with nothing written in them."""
    if style == "direct":
        return task.answer
    text = worked(task.a, task.b, task.digits)
    return text if style == "worked" else "|" * len(text.rsplit(";", 1)[0]) + ";" + task.answer


def held_out(a: int, b: int) -> bool:
    lo, hi = sorted((a, b))
    return zlib.crc32(f"{lo}+{hi}".encode()) % 10 == 0


def add_tasks(n: int, digits: int, seed: int = 0, split: str = "train") -> list[AddTask]:
    """n tasks drawn with repeats from one side of the split ("train", "test", or "any" for no split)."""
    rng, out = random.Random(seed), []
    lo, hi = 10 ** (digits - 1), 10**digits
    while len(out) < n:
        a, b = rng.randrange(lo, hi), rng.randrange(lo, hi)
        if split == "any" or held_out(a, b) == (split == "test"):
            out.append(AddTask(a, b, digits))
    return out


def make_add(n: int, digits: int, style: str = "direct", seed: int = 0, split: str = "train") -> list:
    """(prompt, reply) pairs for pocket_sft, in one style ("direct" or "worked") or "mixed" half and half."""
    tasks = add_tasks(n, digits, seed, split)
    styles = ["direct", "worked"] if style == "mixed" else [style]
    return [(t.prompt, reply(t, styles[i % len(styles)])) for i, t in enumerate(tasks)]


def final(text: str) -> str:
    return text.rsplit(";", 1)[-1]


def grade_add(task: AddTask, text: str) -> bool:
    return final(text) == task.answer


def style_of(text: str) -> str:
    return "direct" if ";" not in text else "filler" if text.startswith("|") else "worked"


def parse_add(prompt: str) -> AddTask:
    a, b = prompt.rstrip("=").split("+")
    return AddTask(int(a), int(b), len(a))


@torch.no_grad()
def answer_all(model, prompts: list[str], max_new: int = 64, batch: int = 200) -> list[str]:
    """Greedy replies, the pad id never written; a reply stops at the stop id or at the end of the block."""
    out = []
    for s in range(0, len(prompts), batch):
        group = prompts[s:s + batch]
        ids = torch.tensor([TOK.encode(p) for p in group])
        done = torch.zeros(len(group), dtype=torch.bool)
        for _ in range(min(max_new, model.cfg.block_size - ids.shape[1])):
            logits = model(ids)[:, -1]
            logits[:, TOK.pad] = float("-inf")
            nxt = torch.where(done, TOK.stop, logits.argmax(-1))
            ids, done = torch.cat([ids, nxt[:, None]], 1), done | (nxt == TOK.stop)
            if done.all():
                break
        out += [TOK.decode(row[len(TOK.encode(group[0])):]) for row in ids.tolist()]
    return out


def answer_any(model, prompts: list[str], **kw) -> list[str]:
    """answer_all for prompts of any lengths: run in groups of one length, returned in the order given."""
    out, groups = [""] * len(prompts), {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(i)
    for idx in groups.values():
        for i, text in zip(idx, answer_all(model, [prompts[i] for i in idx], **kw), strict=True):
            out[i] = text
    return out


def score(model, tasks: list[AddTask]) -> float:
    texts = answer_all(model, [t.prompt for t in tasks])
    return sum(map(grade_add, tasks, texts)) / len(tasks)


def make_units(n: int, digits: int, style: str = "direct", seed: int = 0, split: str = "train") -> list:
    """A task where writing first buys nothing: the units digit of the sum, "5", or worked as "7+8=15;5"."""
    out = []
    for t in add_tasks(n, digits, seed, split):
        x, y, _, s = columns(t.a, t.b, digits)[0]
        out.append((t.prompt, f"{x}+{y}={s};{s % 10}" if style == "worked" else str(s % 10)))
    return out


def with_demo(prompt: str, demo: tuple[str, str]) -> str:
    """A prompt after one solved example, the two joined by "|"."""
    return demo[0] + demo[1] + "|" + prompt


def make_demos(n: int, digits: int, seed: int = 0, split: str = "train") -> list:
    """The mixed data of a model that can be prompted: each example is in one style, half the time after a solved
    example in the same style, so the style of the demonstration is the style of the reply."""
    rng, out = random.Random(seed), []
    tasks, pool = add_tasks(n, digits, seed, split), add_tasks(1000, digits, seed + 1, "train")
    for t in tasks:
        style = rng.choice(["direct", "worked"])
        prompt = t.prompt
        if rng.random() < 0.5:
            d = rng.choice(pool)
            prompt = with_demo(prompt, (d.prompt, reply(d, style)))
        out.append((prompt, reply(t, style)))
    return out


def make_lookup(n: int, digits: int, style: str = "direct", seed: int = 0, split: str = "train") -> list:
    """A task with nothing to work out: the first digit of the first number, "5", or after copying it, "504;5"."""
    return [(t.prompt, f"{t.a};{str(t.a)[0]}" if style == "worked" else str(t.a)[0])
            for t in add_tasks(n, digits, seed, split)]


SLOT = 40


def in_slot(prompt: str, demo: tuple[str, str] | None = None, slot: int = SLOT) -> str:
    """A prompt after a slot of `slot` characters, "|" padding after one solved example or alone, and a "|"; so the
    sum starts at the same position whatever the slot holds."""
    text = demo[0] + demo[1] if demo else ""
    if len(text) > slot:
        raise ValueError(f"a demonstration of {len(text)} characters does not fit in a slot of {slot}")
    return text.ljust(slot, "|") + "|" + prompt


def make_slotted(n: int, digits: int, seed: int = 0, split: str = "train") -> list:
    """make_demos with every prompt in a slot: half the time it holds a solved example in the reply's style."""
    rng, out = random.Random(seed), []
    tasks, pool = add_tasks(n, digits, seed, split), add_tasks(1000, digits, seed + 1, "train")
    for t in tasks:
        style = rng.choice(["direct", "worked"])
        d = rng.choice(pool) if rng.random() < 0.5 else None
        out.append((in_slot(t.prompt, (d.prompt, reply(d, style)) if d else None), reply(t, style)))
    return out


DATA = {"add": make_add, "units": make_units, "demos": lambda n, digits, style, seed: make_demos(n, digits, seed),
        "slotted": lambda n, digits, style, seed: make_slotted(n, digits, seed), "lookup": make_lookup}


def crop(pairs: list, block: int) -> list:
    """Cut each reply so that prompt, reply and stop id fit in a block of `block` ids, as a naive loader would."""
    return [(p, r[: max(0, block - len(p) - 1)]) for p, r in pairs]


def fit(model, examples, updates=None, tokens=None, lr=2e-3, batch=32, seed=1, every=0, log=None) -> tuple:
    """pocket_sft's loop, stopped after `updates` updates or once `tokens` padded ids have gone through the model;
    log(update, tokens so far, model) every `every` updates. Returns (updates, tokens)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    done, seen = 0, 0
    model.train()
    while (updates is None or done < updates) and (tokens is None or seen < tokens):
        pick = torch.randint(len(examples), (batch,), generator=g).tolist()
        x, y = pocket_batch(TOK, [examples[i] for i in pick])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        done, seen = done + 1, seen + x.numel()
        if every and done % every == 0:
            model.eval()
            log(done, seen, model)
            model.train()
    model.eval()
    return done, seen


def train(style: str, digits: int, updates=None, tokens=None, seed: int = 1, block: int = 64, batch: int = 32,
          lr: float = 2e-3, n: int = 200_000, task: str = "add", cropped: bool = False, every=0, log=None):
    """A fresh pocket model trained on n examples of one style from the train split. An example longer than the
    block is an error, unless cropped=True. Returns (model, updates, tokens)."""
    data = DATA[task](n, digits, style, seed=100 + seed)
    if cropped:
        data = crop(data, block)
    longest = max(len(p) + len(r) + 1 for p, r in data)
    if longest > block:
        raise ValueError(f"an example of {longest} ids does not fit in a block of {block}")
    model = pocket_model(TOK, T=block, seed=seed)
    return (model, *fit(model, data, updates, tokens, lr, batch, seed, every, log))


def learning_curve(style: str, digits: int, updates: int, every: int = 250, seed: int = 1, block: int = 64) -> dict:
    """Held-out score on 200 test sums every `every` updates, with the padded tokens trained on so far."""
    test, rows = add_tasks(200, digits, seed=7, split="test"), []

    def log(u, seen, model):
        rows.append({"updates": u, "tokens": seen, "score": score(model, test)})

    train(style, digits, updates, seed=seed, block=block, every=every, log=log)
    return {"curve": rows}


TRAINING = (train, fit, crop, make_add, make_units, make_demos, with_demo, add_tasks, held_out, worked, columns, reply,
            pocket_model, pocket_batch)


def _code(task: str = "add") -> list:
    """The sources a trained model depends on: the training code, and the slotted data's for that task."""
    import inspect

    extra = {"slotted": (make_slotted, in_slot), "lookup": (make_lookup,)}.get(task, ())
    return [inspect.getsource(f) for f in (*TRAINING, *extra)]


learning_curve.deps = (score, answer_all, grade_add, final, *TRAINING)


def trained(style: str, digits: int, updates=None, seed: int = 1, block: int = 64, **kw):
    """train(...) run once in a pinned subprocess, its weights cached; returns the model in eval mode."""
    from lab.runcache import cached_run, fingerprint

    spec = dict(style=style, digits=digits, updates=updates, seed=seed, block=block, **kw)
    stem = f"pst15-{fingerprint(_code(kw.get('task', 'add')), CHARS, sorted(spec.items()), torch.__version__)}"
    path = cached_run(stem, [sys.executable, "-m", "lab.reasoning", json.dumps({"stem": stem, **spec})],
                      outputs=(".pt",))
    model = pocket_model(TOK, T=block, seed=seed)
    model.load_state_dict(torch.load(path / f"{stem}.pt", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    from lab.runcache import atomic_save, cache_dir

    torch.set_num_threads(1)
    spec = json.loads(sys.argv[1])
    stem = spec.pop("stem")
    atomic_save(train(**spec)[0].state_dict(), cache_dir() / f"{stem}.pt")


# RL with verifiable rewards (Book 9 ch. 16): the grader is the reward, a program that knows the sums.
def sample_texts(model, prompts: list[str], k: int = 1, temperature: float = 1.0, seed: int = 0, batch: int = 256):
    """k sampled replies per prompt (prompts of one length), the pad id never drawn; returns texts, k per prompt."""
    from lab.rollouts import replies, sample_rollouts

    out = []
    step = max(1, batch // k)
    for s in range(0, len(prompts), step):
        group = [TOK.encode(p) for p in prompts[s:s + step]]
        ro = sample_rollouts(model, group, model.cfg.block_size - len(group[0]), k=k, temperature=temperature,
                             stop=TOK.stop, seed=seed + s, forbid=[TOK.pad])
        out += replies(TOK, ro)
    return out


def evaluate(model, digits: int, n: int = 400, seed: int = 7) -> dict:
    """Greedy and sampled score on n held-out sums, the share of sampled replies in the worked style, and the mean
    length in ids of sampled replies (stop id included)."""
    tasks = add_tasks(n, digits, seed=seed, split="test")
    greedy = answer_all(model, [t.prompt for t in tasks])
    sampled = sample_texts(model, [t.prompt for t in tasks], seed=seed)
    return {"greedy": sum(map(grade_add, tasks, greedy)) / n, "sampled": sum(map(grade_add, tasks, sampled)) / n,
            "share": sum(style_of(x) == "worked" for x in sampled) / n,
            "length": sum(len(x) + 1 for x in sampled) / n}


def loose_grade(task: AddTask, text: str) -> bool:
    """A careless grader: right when every digit of the sum appears somewhere in the reply."""
    return set(task.answer) <= set(text)


GRADERS = {"exact": grade_add, "loose": loose_grade}


def rlvr_step(model, opt, tasks: list[AddTask], k: int = 4, temperature: float = 1.0, grader=grade_add,
              seed: int = 0) -> dict:
    """One update: k samples per task, reward 1 or 0 from the grader, then lab.rl_llm.pg_step: REINFORCE on each
    reply's summed log-probability, the baseline the mean reward of the same task's k samples."""
    from lab.rl_llm import pg_step
    from lab.rollouts import replies, sample_rollouts

    prompts = [TOK.encode(t.prompt) for t in tasks]
    ro = sample_rollouts(model, prompts, model.cfg.block_size - len(prompts[0]), k=k, temperature=temperature,
                         stop=TOK.stop, seed=seed, forbid=[TOK.pad])
    texts = replies(TOK, ro)
    reward = [float(grader(tasks[i // k], x)) for i, x in enumerate(texts)]
    pg_step(model, ro, reward, opt, k, temperature, forbid=[TOK.pad])
    return {"reward": sum(reward) / len(reward), "share": sum(style_of(x) == "worked" for x in texts) / len(texts),
            "length": ro.lengths.float().mean().item(), "texts": texts}


def rlvr(model, digits: int, updates: int, k: int = 4, prompts: int = 16, lr: float = 3e-4, temperature: float = 1.0,
         grader=grade_add, seed: int = 1, every: int = 10, log=None) -> list[dict]:
    """The loop: each update draws `prompts` training sums and calls rlvr_step; every `every` updates log(update,
    model) may add measurements to the row. Returns one row of stats per update (texts dropped)."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rows = []
    for u in range(1, updates + 1):
        tasks = add_tasks(prompts, digits, seed=rng.randrange(10**9), split="train")
        stats = rlvr_step(model, opt, tasks, k, temperature, grader, seed=rng.randrange(10**9))
        stats.pop("texts")
        stats["update"] = u
        if log and every and u % every == 0:
            stats.update(log(u, model) or {})
        rows.append(stats)
    return rows


def measure(model, digits: int, n: int = 400, seed: int = 7) -> dict:
    """evaluate(), plus the sampled score within each style and the count of sampled replies of each length in ids
    (stop id included)."""
    tasks = add_tasks(n, digits, seed=seed, split="test")
    greedy = answer_all(model, [t.prompt for t in tasks])
    sampled = sample_texts(model, [t.prompt for t in tasks], seed=seed)
    styles, right = [style_of(x) for x in sampled], [grade_add(t, x) for t, x in zip(tasks, sampled, strict=True)]
    out = {"greedy": sum(map(grade_add, tasks, greedy)) / n, "sampled": sum(right) / n,
           "share": styles.count("worked") / n, "length": sum(len(x) + 1 for x in sampled) / n,
           "greedy_share": sum(style_of(x) == "worked" for x in greedy) / n, "lengths": {}}
    for style in ("direct", "worked"):
        hits = [r for r, s in zip(right, styles, strict=True) if s == style]
        out[f"n_{style}"], out[f"right_{style}"] = len(hits), sum(hits)
    for x in sampled:
        out["lengths"][str(len(x) + 1)] = out["lengths"].get(str(len(x) + 1), 0) + 1
    return out


def make_sloppy(n: int, digits: int, style: str = "mixed", seed: int = 0, split: str = "train",
                wrong: float = 0.6) -> list:
    """make_add's mixture, except that a share `wrong` of the worked replies end in a sum whose last digit is one too
    high (mod 10): a seed whose worked style is the weaker one."""
    rng = random.Random(seed + 1)
    out = []
    for p, r in make_add(n, digits, "mixed", seed, split):
        if ";" in r and rng.random() < wrong:
            r = r[:-1] + str((int(r[-1]) + 1) % 10)
        out.append((p, r))
    return out


DATA["sloppy"] = make_sloppy


def seed_policy(start: str, digits: int, sft: int, seed: int):
    """The model RL starts from: "mixed" (trained(), cached), "sloppy" (trained here on make_sloppy), "random"
    (an untrained pocket model)."""
    if start == "random":
        return pocket_model(TOK, T=64, seed=seed).eval()
    if start == "sloppy":
        return train("mixed", digits, updates=sft, seed=seed, task="sloppy")[0]
    return trained(start, digits, updates=sft, seed=seed)


def rlvr_trial(digits: int = 3, sft: int = 1500, seed: int = 1, updates: int = 200, start: str = "mixed",
               temperature: float = 1.0, grader: str = "exact", k: int = 4, prompts: int = 16, lr: float = 3e-4,
               every: int = 10, n: int = 400) -> dict:
    """RL with a grader's reward from a seed policy: measure() at the start and every `every` updates, and the
    training rows (the batch's mean reward, worked share and length)."""
    model = seed_policy(start, digits, sft, seed)
    points = [{"update": 0, **measure(model, digits, n)}]

    def log(u, m):
        points.append({"update": u, **measure(m, digits, n)})

    rows = rlvr(model, digits, updates, k, prompts, lr, temperature, GRADERS[grader], seed, every, log)
    return {"points": points, "rows": rows}


RL_CODE = (rlvr, rlvr_step, measure, sample_texts, answer_all, grade_add, loose_grade, final, style_of, seed_policy,
           make_sloppy, *TRAINING)


def _rl_deps() -> tuple:
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    return (pg_step, logp_of_rollout, sample_rollouts, replies)


rlvr_trial.deps = (*RL_CODE, *_rl_deps())


# A learned verifier (Book 9 ch. 16): a scorer trained on the seed's own replies, labelled by the grader.
def verifier_data(model, digits: int, n: int, k: int, seed: int) -> list:
    """(prompt, reply, right) for k sampled replies to each of n training sums."""
    tasks = add_tasks(n, digits, seed=seed, split="train")
    texts = sample_texts(model, [t.prompt for t in tasks], k=k, seed=seed)
    return [(tasks[i // k].prompt, x, grade_add(tasks[i // k], x)) for i, x in enumerate(texts)]


def train_verifier(rows: list, steps: int = 2000, lr: float = 2e-3, batch: int = 64, seed: int = 1):
    """lab.preference's PocketRM read as a logit: trained by cross-entropy to say whether a reply is right."""
    from lab.preference import PocketRM, reply_batch

    v = PocketRM(TOK.vocab_size, d=32, N=1, T=80, seed=seed)  # a reply cut at the block, plus the stop
    opt = torch.optim.AdamW(v.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    v.train()
    for _ in range(steps):
        b = [rows[i] for i in torch.randint(len(rows), (batch,), generator=g).tolist()]
        logit = v(*reply_batch(TOK, [r[0] for r in b], [r[1] for r in b]))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor([float(r[2]) for r in b]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return v.eval()


def vote(texts: list[str]) -> str:
    """The most frequent final answer, the first written on a tie."""
    answers = [final(x) for x in texts]
    return max(answers, key=lambda a: (answers.count(a), -answers.index(a)))


def verifier_trial(digits: int = 3, sft: int = 1500, seed: int = 1, n: int = 2000, k: int = 4, steps: int = 2000,
                   sizes: tuple = (1, 2, 4, 8, 16), n_test: int = 400) -> dict:
    """The seed policy's held-out score with one sample, with the verifier's pick of N samples, with a vote over
    N, and the share of sums with at least one right sample among N; and the verifier's accuracy on test replies,
    in each style."""
    from lab.preference import rewards

    model = trained("mixed", digits, updates=sft, seed=seed)
    rows = verifier_data(model, digits, n, k, seed=1000 + seed)
    v = train_verifier(rows, steps, seed=seed)
    tasks, m = add_tasks(n_test, digits, seed=7, split="test"), max(sizes)
    texts = sample_texts(model, [t.prompt for t in tasks], k=m, seed=3)
    prompts = [tasks[i // m].prompt for i in range(len(texts))]
    s = rewards(v, TOK, prompts, texts).view(n_test, m)
    right = torch.tensor([grade_add(tasks[i // m], x) for i, x in enumerate(texts)]).view(n_test, m)
    out = {"train_right": sum(r[2] for r in rows) / len(rows), "sizes": {}}
    for size in sizes:
        pick = s[:, :size].argmax(1)
        out["sizes"][str(size)] = {
            "plain": right[:, 0].float().mean().item(),
            "verifier": right[torch.arange(n_test), pick].float().mean().item(),
            "vote": sum(vote(texts[i * m:i * m + size]) == t.answer for i, t in enumerate(tasks)) / n_test,
            "any": right[:, :size].any(1).float().mean().item()}
    said = (s > 0).flatten()
    styles = [style_of(x) for x in texts]
    for style in ("direct", "worked"):
        idx = torch.tensor([y == style for y in styles])
        out[f"accuracy_{style}"] = (said[idx] == right.flatten()[idx]).float().mean().item()
        out[f"right_{style}"] = right.flatten()[idx].float().mean().item()
        out[f"n_{style}"] = int(idx.sum())
    return out


def _verifier_deps() -> tuple:
    from lab.preference import PocketRM, reply_batch, rewards

    return (verifier_data, train_verifier, vote, sample_texts, grade_add, final, style_of, PocketRM, reply_batch,
            rewards, *TRAINING, *_rl_deps())


verifier_trial.deps = _verifier_deps()


# Variants for the exercises of ch. 16: no baseline, partial credit, the verifier as the reward, the units task.
def grade_units(task: AddTask, text: str) -> bool:
    return final(text) == task.answer[-1]


def partial_credit(task: AddTask, text: str) -> float:
    """The share of the sum's digits written right, aligned from the units; 0 for a reply with no number to read."""
    got, want = final(text), task.answer
    if not got.isdigit():
        return 0.0
    return sum(a == b for a, b in zip(got[::-1], want[::-1], strict=False)) / max(len(got), len(want))


def make_units_mixed(n: int, digits: int, style: str = "mixed", seed: int = 0, split: str = "train") -> list:
    """make_units in both styles, alternating, as make_add's mixture."""
    pairs = [make_units(n, digits, s, seed, split) for s in ("direct", "worked")]
    return [pairs[i % 2][i] for i in range(n)]


DATA["units_mixed"] = make_units_mixed


def measure_with(model, digits: int, grade, n: int = 400, seed: int = 7) -> dict:
    """measure() with another grader: greedy and sampled score, worked share, and the sampled score in each style."""
    tasks = add_tasks(n, digits, seed=seed, split="test")
    greedy = answer_all(model, [t.prompt for t in tasks])
    sampled = sample_texts(model, [t.prompt for t in tasks], seed=seed)
    styles, right = [style_of(x) for x in sampled], [bool(grade(t, x)) for t, x in zip(tasks, sampled, strict=True)]
    out = {"greedy": sum(bool(grade(t, x)) for t, x in zip(tasks, greedy, strict=True)) / n,
           "sampled": sum(right) / n, "share": styles.count("worked") / n,
           "length": sum(len(x) + 1 for x in sampled) / n}
    for style in ("direct", "worked"):
        hits = [r for r, s in zip(right, styles, strict=True) if s == style]
        out[f"n_{style}"], out[f"right_{style}"] = len(hits), sum(hits)
    out["examples"] = [[t.prompt, x] for t, x in zip(tasks[:6], sampled[:6], strict=True)]
    return out


def variant_trial(digits: int = 3, sft: int = 1500, seed: int = 1, updates: int = 200, task: str = "add",
                  baseline: bool = True, reward: str = "exact", k: int = 4, prompts: int = 16, lr: float = 3e-4,
                  every: int = 10, n: int = 400) -> dict:
    """rlvr_trial's loop with one thing changed: the task ("add" or "units"), the baseline (none: the reward is the
    advantage), or the reward ("exact", "partial", "loose", or "verifier": the probability a learned verifier gives that
    the reply is right). Measured with the task's exact grader; with nothing changed it is rlvr_trial's run."""
    from lab.preference import rewards
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    grade = grade_units if task == "units" else grade_add
    if task == "units":
        model = train("mixed", digits, updates=sft, seed=seed, task="units_mixed")[0]
    else:
        model = trained("mixed", digits, updates=sft, seed=seed)
    if reward == "verifier":
        v = train_verifier(verifier_data(model, digits, 2000, 4, seed=1000 + seed), seed=seed)

        def pay(tasks, texts):
            return torch.sigmoid(rewards(v, TOK, [t.prompt for t in tasks], texts)).tolist()
    else:
        one = {"partial": partial_credit, "loose": loose_grade}.get(reward, grade)

        def pay(tasks, texts):
            return [float(one(t, x)) for t, x in zip(tasks, texts, strict=True)]

    rng, opt = random.Random(seed), torch.optim.AdamW(model.parameters(), lr=lr)
    points, rows = [{"update": 0, **measure_with(model, digits, grade, n)}], []
    for u in range(1, updates + 1):
        batch = add_tasks(prompts, digits, seed=rng.randrange(10**9), split="train")
        ro = sample_rollouts(model, [TOK.encode(t.prompt) for t in batch], model.cfg.block_size - len(batch[0].prompt),
                             k=k, stop=TOK.stop, seed=rng.randrange(10**9), forbid=[TOK.pad])
        texts = replies(TOK, ro)
        paid = pay([batch[i // k] for i in range(len(texts))], texts)
        if baseline:
            pg_step(model, ro, paid, opt, k, forbid=[TOK.pad])
        else:  # REINFORCE with no baseline: every reply's log-probability weighted by its own reward
            logp = (logp_of_rollout(model, ro, 1.0, [TOK.pad]) * ro.mask).sum(1)
            loss = -(torch.tensor(paid) * logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rows.append({"update": u, "reward": sum(paid) / len(paid),
                     "right": sum(grade(batch[i // k], x) for i, x in enumerate(texts)) / len(texts)})
        if every and u % every == 0:
            points.append({"update": u, **measure_with(model, digits, grade, n)})
    return {"points": points, "rows": rows}


variant_trial.deps = (grade_units, partial_credit, make_units_mixed, make_units, measure_with, loose_grade,
                      *_verifier_deps())


# Policy optimisation at scale (Book 9 ch. 17): what is subtracted from each reward, and how a batch is made.
# The defaults of group_trial replay rlvr_trial: same draws, same arithmetic, same numbers.
def grpo_advantages(rewards, k: int, baseline: str = "group", normalise: bool = False, eps: float = 0.0,
                    values=None) -> torch.Tensor:
    """Advantages of rewards laid out k per prompt, prompt after prompt (reply i answers prompt i // k). Baselines:
    "none" (the reward itself), "batch" (minus the batch's mean), "group" (minus the mean of the prompt's k rewards,
    GRPO's), "loo" (minus the mean of the prompt's k - 1 other rewards), "value" (minus values[i], a learned
    prediction for the prompt), "swapped" (the group mean over a wrong reshape: k rows of B/k, a bug).
    normalise divides each by its group's standard deviation plus eps."""
    r = torch.as_tensor(rewards, dtype=torch.float)
    g = r.view(-1, k)
    if baseline == "none":
        a = r.clone()
    elif baseline == "batch":
        a = r - r.mean()
    elif baseline == "group":
        a = (g - g.mean(1, keepdim=True)).view(-1)
    elif baseline == "loo":
        a = (g - (g.sum(1, keepdim=True) - g) / (k - 1)).view(-1)
    elif baseline == "value":
        a = r - torch.as_tensor(values, dtype=torch.float)
    elif baseline == "swapped":
        w = r.view(k, -1)
        a = (w - w.mean(0, keepdim=True)).view(-1)
    else:
        raise ValueError(f"unknown baseline {baseline!r}")
    if normalise:
        a = (a.view(-1, k) / (g.std(1, keepdim=True) + eps)).view(-1)
    return a


def zero_advantage_share(rewards, k: int) -> float:
    """The share of groups whose k rewards are all equal: their group-relative advantages are all zero."""
    g = torch.as_tensor(rewards, dtype=torch.float).view(-1, k)
    return (g.max(1).values == g.min(1).values).float().mean().item()


def length_normalise(weighted: torch.Tensor, lengths: torch.Tensor, length: str = "sum") -> torch.Tensor:
    """The loss from each reply's summed, advantage-weighted log-probability: "sum" averages the sums over replies
    (no normalisation); "reply" divides each by its length first (each reply weighs the same); "token" divides the
    total by the number of tokens in the batch (each token weighs the same)."""
    if length == "sum":
        return -weighted.mean()
    if length == "reply":
        return -(weighted / lengths).mean()
    if length == "token":
        return -weighted.sum() / lengths.sum()
    raise ValueError(f"unknown length rule {length!r}")


def flat_grad(model) -> torch.Tensor:
    """Every parameter's gradient, in one vector."""
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def sample_group(model, tasks: list[AddTask], k: int = 4, temperature: float = 1.0, seed: int = 0) -> tuple:
    """k samples per task, as rlvr_step draws them, and the grader's rewards: (rollout, rewards, texts)."""
    from lab.rollouts import replies, sample_rollouts

    prompts = [TOK.encode(t.prompt) for t in tasks]
    ro = sample_rollouts(model, prompts, model.cfg.block_size - len(prompts[0]), k=k, temperature=temperature,
                         stop=TOK.stop, seed=seed, forbid=[TOK.pad])
    texts = replies(TOK, ro)
    return ro, [float(grade_add(tasks[i // k], x)) for i, x in enumerate(texts)], texts


def surrogate(model, ro, adv: torch.Tensor, temperature: float = 1.0, clip=None) -> torch.Tensor:
    """Each reply's advantage-weighted log-probability, summed over its tokens; with clip, PPO's clipped ratio to the
    probabilities the rollout was sampled with, token by token."""
    from lab.rl_llm import logp_of_rollout

    logp = logp_of_rollout(model, ro, temperature, [TOK.pad])
    if clip is None:
        return (logp * ro.mask).sum(1) * adv
    ratio = (logp - ro.logp).exp()
    a = adv[:, None]
    s = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    return (s * ro.mask).sum(1)


def group_update(model, opt, parts: list, temperature: float = 1.0, length: str = "sum", epochs: int = 1,
                 clip=None) -> dict:
    """One update from parts, a list of (rollout, advantages): the loss of length_normalise over all their replies,
    `epochs` optimiser steps on the same samples (clipped when clip is set), gradients clipped to norm 1 as in
    pg_step. Returns the loss and gradient norm of the last step, the KL from the sampling policy after the update
    (mean over tokens) and the share of tokens whose ratio left the clip range."""
    from lab.rl_llm import logp_of_rollout

    lengths = torch.cat([ro.lengths for ro, _ in parts]).float()
    for _ in range(epochs):
        weighted = torch.cat([surrogate(model, ro, a, temperature, clip) for ro, a in parts])
        loss = length_normalise(weighted, lengths, length)
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    kl = out = 0.0
    with torch.no_grad():
        for ro, _ in parts:
            d = (ro.logp - logp_of_rollout(model, ro, temperature, [TOK.pad]))[ro.mask]
            kl, out = kl + d.sum().item(), out + ((-d).exp().sub(1).abs() > (clip or 0.2)).sum().item()
    tokens = lengths.sum().item()
    return {"loss": loss.item(), "grad_norm": norm.item(), "kl_old": kl / tokens, "clipped": out / tokens}


def prompt_values(v, tasks: list[AddTask], k: int = 4) -> torch.Tensor:
    """A learned value of each prompt (a PocketRM reading the prompt alone), repeated k times."""
    ids = torch.tensor([TOK.encode(t.prompt) for t in tasks])
    return v(ids, torch.full((len(ids),), ids.shape[1] - 1)).repeat_interleave(k)


def make_value(seed: int):
    from lab.preference import PocketRM

    v = PocketRM(TOK.vocab_size, d=32, N=1, T=16, seed=seed)
    return v, torch.optim.AdamW(v.parameters(), lr=2e-3)


def fit_value(v, vopt, tasks: list[AddTask], rewards, k: int = 4) -> float:
    """One step of squared error between the value of each reply's prompt and the reply's reward."""
    loss = (prompt_values(v, tasks, k) - torch.as_tensor(rewards)).pow(2).mean()
    vopt.zero_grad()
    loss.backward()
    vopt.step()
    return loss.item()


def group_trial(digits: int = 3, sft: int = 1500, seed: int = 1, updates: int = 200, k: int = 4, prompts: int = 16,
                lr: float = 3e-4, baseline: str = "group", normalise: bool = False, eps: float = 0.0,
                length: str = "sum", epochs: int = 1, clip=None, dynamic: bool = False, rounds: int = 8,
                every: int = 10, n: int = 400) -> dict:
    """rlvr_trial's loop with its parts exposed: the baseline, the division by the group's standard deviation,
    the number of samples per prompt (k, with `prompts` prompts per update), the length rule, PPO epochs on each
    batch, and dynamic sampling (draw `prompts` more prompts, up to `rounds` times, until `prompts` groups with
    unequal rewards are in hand; only those train). Rows: the reward and worked share of the first draw, its
    zero-advantage share, samples drawn, gradient norm, KL to the sampling policy and to the seed. Stops at the
    first loss that is not finite and records the update."""
    import copy

    model = trained("mixed", digits, updates=sft, seed=seed)
    reference = copy.deepcopy(model)
    v, vopt = make_value(seed) if baseline == "value" else (None, None)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    points, rows = [{"update": 0, **measure(model, digits, n)}], []
    for u in range(1, updates + 1):
        tasks = add_tasks(prompts, digits, seed=rng.randrange(10**9), split="train")
        ro, r, texts = sample_group(model, tasks, k, seed=rng.randrange(10**9))
        row = {"update": u, "reward": sum(r) / len(r), "length": ro.lengths.float().mean().item(),
               "share": sum(style_of(x) == "worked" for x in texts) / len(texts), "zero": zero_advantage_share(r, k),
               "samples": len(r)}
        with torch.no_grad():
            from lab.rl_llm import logp_of_rollout

            ref = logp_of_rollout(reference, ro, 1.0, [TOK.pad])
            row["kl_ref"] = (((ro.logp - ref) * ro.mask).sum(1)).mean().item()
        values = prompt_values(v, tasks, k).detach() if v is not None else None
        parts = [(ro, grpo_advantages(r, k, baseline, normalise, eps, values))]
        if dynamic:
            parts, kept, drawn = [], 0, 0
            for _ in range(rounds):
                g = torch.tensor(r).view(-1, k)
                useful = [j for j in range(len(g)) if g[j].max() > g[j].min()][:prompts - kept]
                if useful:
                    from lab.rl_llm import subset

                    idx = torch.tensor([j * k + i for j in useful for i in range(k)])
                    parts.append((subset(ro, idx), grpo_advantages([r[i] for i in idx], k, baseline, normalise, eps)))
                kept, drawn = kept + len(useful), drawn + len(r)
                if kept >= prompts:
                    break
                tasks = add_tasks(prompts, digits, seed=rng.randrange(10**9), split="train")
                ro, r, _ = sample_group(model, tasks, k, seed=rng.randrange(10**9))
            row["samples"], row["kept"] = drawn, kept
        if parts:
            row.update(group_update(model, opt, parts, 1.0, length, epochs, clip))
        if v is not None:
            row["value_loss"] = fit_value(v, vopt, tasks, r, k)
        rows.append(row)
        if not math.isfinite(row.get("loss", 0.0)):
            return {"points": points, "rows": rows, "nan_at": u}
        if every and u % every == 0:
            points.append({"update": u, **measure(model, digits, n)})
    return {"points": points, "rows": rows, "nan_at": None}


GROUP_CODE = (grpo_advantages, zero_advantage_share, length_normalise, sample_group, surrogate, group_update,
              prompt_values, make_value, fit_value)


def gradient_stats(digits: int = 3, sft: int = 1500, seed: int = 1, at: int = 0, batches: int = 200, k: int = 4,
                   prompts: int = 16, value_batches=(0, 25, 100, 400), draw: int = 5) -> dict:
    """The policy frozen (the seed, or after `at` updates of the chapter's loop): `batches` fresh batches, and for
    each baseline the gradient of the loss on each batch. Per baseline: the variance of the gradient summed over
    parameters (the trace of its covariance), the squared norm of its mean, and an unbiased estimate of that norm
    (the mean's square minus variance / batches). The value baseline is trained on fresh batches of its own, and
    measured after each count in value_batches."""
    model = trained("mixed", digits, updates=sft, seed=seed)
    if at:
        rlvr(model, digits, at, seed=seed)
    rng, data = random.Random(draw), []
    for _ in range(batches):
        tasks = add_tasks(prompts, digits, seed=rng.randrange(10**9), split="train")
        ro, r, _ = sample_group(model, tasks, k, seed=rng.randrange(10**9))
        data.append((tasks, ro, r))

    def stats(advantage) -> dict:
        s = s2 = None
        for tasks, ro, r in data:
            model.zero_grad()
            length_normalise(surrogate(model, ro, advantage(tasks, r)), ro.lengths.float()).backward()
            g = flat_grad(model).double()
            s, s2 = (g, g * g) if s is None else (s + g, s2 + g * g)
        mean = s / batches
        var = ((s2 / batches - mean * mean) * batches / (batches - 1)).sum().item()
        sq = (mean * mean).sum().item()
        return {"variance": var, "mean_sq": sq, "signal": sq - var / batches}

    out = {"zero": sum(zero_advantage_share(r, k) for _, _, r in data) / batches,
           "reward": sum(sum(r) / len(r) for _, _, r in data) / batches, "baselines": {}, "value": {}}
    for b in ("none", "batch", "group", "loo", "swapped"):
        out["baselines"][b] = stats(lambda tasks, r, b=b: grpo_advantages(r, k, b))
    out["baselines"]["group_std"] = stats(lambda tasks, r: grpo_advantages(r, k, "group", True, 1e-6))
    v, vopt = make_value(seed)
    vrng, trained_on = random.Random(draw + 1), 0
    for target in value_batches:
        while trained_on < target:
            tasks = add_tasks(prompts, digits, seed=vrng.randrange(10**9), split="train")
            with torch.no_grad():
                _, r, _ = sample_group(model, tasks, k, seed=vrng.randrange(10**9))
            fit_value(v, vopt, tasks, r, k)
            trained_on += 1
        with torch.no_grad():
            mse = sum((prompt_values(v, t, k) - torch.tensor(r)).pow(2).mean().item() for t, _, r in data) / batches
        out["value"][str(target)] = {**stats(lambda tasks, r: grpo_advantages(
            r, k, "value", values=prompt_values(v, tasks, k).detach())), "mse": mse}
    return out


group_trial.deps = (*GROUP_CODE, *RL_CODE, *_rl_deps())
gradient_stats.deps = group_trial.deps


def prompt_accuracy(digits: int = 3, sft: int = 1500, seed: int = 1, n: int = 400, k: int = 32,
                    draw: int = 11) -> dict:
    """How often the seed policy is right on each of n training sums, from k samples each: the spread of difficulty
    that decides how many groups have equal rewards (Book 9 ch. 17, weekend problem)."""
    model = trained("mixed", digits, updates=sft, seed=seed)
    tasks = add_tasks(n, digits, seed=draw, split="train")
    right = []
    for i in range(0, n, 16):
        _, r, _ = sample_group(model, tasks[i:i + 16], k, seed=draw + i)
        right += [sum(r[j * k:(j + 1) * k]) / k for j in range(len(r) // k)]
    return {"accuracy": right, "prompts": [t.prompt for t in tasks]}


prompt_accuracy.deps = (sample_group, grade_add, *TRAINING)
