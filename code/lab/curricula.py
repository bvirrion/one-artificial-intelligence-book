"""Long-horizon tasks and curricula (Book 9 ch. 21), on lab.reasoning's worked sums.

A worked 7-digit sum is about 60 ids, in a block of 96. One-digit sums are left out: they are
81 facts with no rule between them, so a held-out one-digit sum is a fact the model was never
shown; lengths run from 2 to 7 digits.

`rl_run` is RL on 7-digit sums from a seed policy, with the exact reward or with partial
credit. `run` is supervised training of a fresh model for a fixed number of updates, each
batch of one length that a schedule picks: always the top one ("top"), a manual curriculum of
stages ("manual", optionally replaying earlier lengths), every length alike ("uniform"), or a
bandit that prefers the lengths where the model learns fastest ("bandit", after Graves et al.
2017). `selfplay` is a proposer that picks a shape of task and a solver that learns from what
it is given. All three are run through lab.sft.cached.
"""

import math
import random
from dataclasses import dataclass, field

import torch

from lab.pocket import pocket_batch, pocket_model
from lab.reasoning import (
    RL_CODE,
    TOK,
    AddTask,
    _rl_deps,
    add_tasks,
    answer_all,
    columns,
    grade_add,
    held_out,
    partial_credit,
    rlvr,
    sample_texts,
    trained,
    worked,
)

LENGTHS = tuple(range(2, 8))
BLOCK = 96


class WideTask(AddTask):
    """A sum written at seven digits whatever its length, zeros in front: 0000034+0000057=. Its
    worked answer has seven columns, so a short sum is a long one whose top columns are 0+0."""

    @property
    def prompt(self) -> str:
        return f"{self.a:07d}+{self.b:07d}="


def tasks(n: int, length: int, seed: int = 0, split: str = "train", wide: bool = False):
    """lab.reasoning.add_tasks, as WideTask when wide."""
    out = add_tasks(n, length, seed=seed, split=split)
    return [WideTask(t.a, t.b, t.digits) for t in out] if wide else out


def pool(length: int, n: int = 20_000, seed: int = 0, wide: bool = False) -> list:
    """n (prompt, worked reply) pairs of `length` digits from the train split."""
    cols = 7 if wide else length
    return [(t.prompt, worked(t.a, t.b, cols)) for t in tasks(n, length, 100 + seed + length,
                                                              wide=wide)]


def solved(model, batch: list) -> float:
    """The share of the tasks a greedy reply gets right. Unlike lab.reasoning.score, which
    stops a reply after 64 ids, a reply may run to the end of the block: one worked 7-digit sum
    in eight is longer than 64."""
    texts = answer_all(model, [t.prompt for t in batch], max_new=BLOCK)
    return sum(map(grade_add, batch, texts)) / len(batch)


def length_scores(model, lengths=LENGTHS, n: int = 200, seed: int = 7, wide: bool = False):
    """Greedy held-out score at each length, on n test sums."""
    return {k: solved(model, tasks(n, k, seed, "test", wide)) for k in lengths}


# RL at seven digits: a reward with no credit, and partial credit.
def seed_model(sft: int, seed: int):
    """The seed policy: a pocket model of block 96 trained on worked 7-digit sums for `sft`
    updates (lab.reasoning.trained, weights cached)."""
    return trained("worked", 7, updates=sft, seed=seed, block=BLOCK)


def digit_report(model, n: int = 200, seed: int = 7) -> dict:
    """Greedy replies to n held-out 7-digit sums: the exact score, the mean partial credit, and
    the share of the sum's seven low digits written right, split by whether a carry comes into
    that column."""
    batch = add_tasks(n, 7, seed=seed, split="test")
    texts = answer_all(model, [t.prompt for t in batch], max_new=BLOCK)
    hit = {0: [0, 0], 1: [0, 0]}
    for t, x in zip(batch, texts, strict=True):
        got = x.rsplit(";", 1)[-1][::-1]
        for i, (_, _, carry, s) in enumerate(columns(t.a, t.b, 7)):
            hit[carry][0] += i < len(got) and got[i] == str(s % 10)
            hit[carry][1] += 1
    return {"exact": sum(map(grade_add, batch, texts)) / n,
            "partial": sum(map(partial_credit, batch, texts)) / n,
            "no_carry": hit[0][0] / hit[0][1], "carry": hit[1][0] / hit[1][1]}


def exact(task, text: str) -> float:
    return float(grade_add(task, text))


GRADERS = {"exact": exact, "partial": partial_credit}


def rl_run(grader: str = "exact", sft: int = 600, seed: int = 1, updates: int = 150,
           every: int = 25, lr: float = 3e-4) -> dict:
    """lab.reasoning.rlvr on 7-digit sums from seed_model(sft, seed): 16 prompts, 4 samples
    each. digit_report at the start and every `every` updates, and per update the batch's mean
    reward."""
    model = seed_model(sft, seed)
    points = [{"update": 0, **digit_report(model)}]

    def log(u, m):
        points.append({"update": u, **digit_report(m)})

    rows = rlvr(model, 7, updates, lr=lr, grader=GRADERS[grader], seed=seed, every=every,
                log=log)
    return {"points": points, "reward": [r["reward"] for r in rows]}


# Schedules.
@dataclass
class Stage:
    length: int
    threshold: float


@dataclass
class Curriculum:
    """Stages in order; the run moves on when the held-out score at the current stage's length
    reaches its threshold. With replay > 0, that share of batches comes from an earlier stage,
    chosen uniformly."""

    stages: list
    replay: float = 0.0
    at: int = 0

    def length(self, rng: random.Random) -> int:
        if self.at and rng.random() < self.replay:
            return self.stages[rng.randrange(self.at)].length
        return self.stages[self.at].length

    def update(self, scores: dict) -> None:
        stage = self.stages[self.at]
        if self.at + 1 < len(self.stages) and scores[stage.length] >= stage.threshold:
            self.at += 1


@dataclass
class ExpBandit:
    """Exp3.S, the bandit of Graves et al. 2017. Arm i is drawn with probability (1 - eps)
    softmax(w)_i + eps / n. A reward r for arm i, rescaled to [-1, 1] between the 20th and
    80th percentiles of the rewards seen so far, adds lr r / p_i to w_i; then each weight
    is mixed with the mean (`share`), so that an arm left behind can come back."""

    n: int
    lr: float = 0.1
    eps: float = 0.05
    share: float = 0.01
    seed: int = 0
    w: list = field(default_factory=list)
    seen: list = field(default_factory=list)

    def __post_init__(self):
        self.w = self.w or [0.0] * self.n
        self.rng = random.Random(self.seed)

    def probs(self) -> list:
        top = max(self.w)
        e = [math.exp(x - top) for x in self.w]
        return [(1 - self.eps) * x / sum(e) + self.eps / self.n for x in e]

    def choose(self) -> int:
        return self.rng.choices(range(self.n), weights=self.probs())[0]

    def rescale(self, r: float) -> float:
        self.seen.append(r)
        s = sorted(self.seen[-1000:])
        lo, hi = s[int(0.2 * (len(s) - 1))], s[int(0.8 * (len(s) - 1))]
        if hi <= lo:
            return 0.0
        return 2 * (min(max(r, lo), hi) - lo) / (hi - lo) - 1

    def update(self, arm: int, r: float) -> None:
        p = self.probs()[arm]
        self.w[arm] += self.lr * self.rescale(r) / p
        mean = sum(self.w) / self.n
        self.w = [(1 - self.share) * x + self.share * mean for x in self.w]


def learning_progress(before: float, after: float) -> float:
    """Prediction gain: how much the loss on a batch fell from the update on that batch."""
    return before - after


def _loss(model, batch) -> tuple:
    """The batch's mean loss over reply ids, and how many padded ids went through the model."""
    x, y = pocket_batch(TOK, batch)
    logits = model(x).flatten(0, 1)
    return torch.nn.functional.cross_entropy(logits, y.flatten(), ignore_index=-100), x.numel()


def run(schedule: str = "top", seed: int = 1, updates: int = 3000, check: int = 250,
        threshold: float = 0.8, replay: float = 0.0, lr: float = 2e-3, batch: int = 32,
        bandit_lr: float = 0.1, eps: float = 0.05, stage_every: int = 50, wide: bool = False,
        log=None) -> dict:
    """A fresh pocket model trained for `updates` updates, each batch of one length picked by
    the schedule, every length scored every `check` updates. Returns one row per check
    (update, padded ids so far, scores, the manual stage, the bandit's probabilities), the
    batches drawn at each length, and the bandit's rewards per length; log(row) sees each
    row as it is made. The manual stage is checked every `stage_every` updates, on 100
    held-out sums of its length. With wide=True every sum is a WideTask."""
    data = {k: pool(k, seed=seed, wide=wide) for k in LENGTHS}
    model = pocket_model(TOK, T=BLOCK, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g, rng = torch.Generator().manual_seed(seed), random.Random(seed)
    plan = Curriculum([Stage(k, threshold) for k in LENGTHS], replay=replay)
    bandit = ExpBandit(len(LENGTHS), lr=bandit_lr, eps=eps, seed=seed)
    rows, seen = [], 0
    drawn, gains = {k: 0 for k in LENGTHS}, {k: [] for k in LENGTHS}
    model.train()
    for u in range(1, updates + 1):
        if schedule == "top":
            k = LENGTHS[-1]
        elif schedule == "manual":
            k = plan.length(rng)
        elif schedule == "uniform":
            k = rng.choice(LENGTHS)
        else:
            k = LENGTHS[bandit.choose()]
        pick = torch.randint(len(data[k]), (batch,), generator=g).tolist()
        examples = [data[k][i] for i in pick]
        loss, ids = _loss(model, examples)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if schedule == "bandit":
            with torch.no_grad():
                gain = learning_progress(loss.item(), _loss(model, examples)[0].item())
            bandit.update(LENGTHS.index(k), gain)
            gains[k].append(round(gain, 5))
        drawn[k] += 1
        seen += ids
        if schedule == "manual" and u % stage_every == 0:
            model.eval()
            now = plan.stages[plan.at].length
            plan.update({now: solved(model, tasks(100, now, 7, "test", wide))})
            model.train()
        if u % check == 0:
            model.eval()
            scores = length_scores(model, wide=wide)
            model.train()
            rows.append({"update": u, "ids": seen, "scores": scores,
                         "stage": plan.stages[plan.at].length,
                         "probs": [round(p, 4) for p in bandit.probs()]})
            if log:
                log(rows[-1])
    return {"rows": rows, "drawn": drawn, "gains": gains}


def _deps() -> tuple:
    from lab import reasoning as r

    return (WideTask, tasks, pool, solved, length_scores, Stage, Curriculum, ExpBandit,
            learning_progress, _loss, r.add_tasks, r.reply, r.worked, r.columns, r.held_out,
            r.answer_all, r.grade_add, r.final, pocket_model, pocket_batch)


run.deps = _deps()
rl_run.deps = (seed_model, digit_report, exact, partial_credit, *RL_CODE, *_rl_deps())


# Self-play in small: a proposer picks the shape of the next batch of tasks.
def carries(task: AddTask) -> int:
    """How many columns of the sum carry into the next."""
    return sum(s >= 10 for _, _, _, s in columns(task.a, task.b, task.digits))


def shaped(n: int, length: int, carry, rng: random.Random, split: str = "train") -> list:
    """n sums of `length` digits from one side of the split, with exactly `carry` carries
    (any number when carry is None)."""
    out, lo, hi = [], 10 ** (length - 1), 10**length
    while len(out) < n:
        t = AddTask(rng.randrange(lo, hi), rng.randrange(lo, hi), length)
        if carry in (None, carries(t)) and held_out(t.a, t.b) == (split == "test"):
            out.append(t)
    return out


ARMS = [(3, c) for c in range(4)] + [(12, None)]


def arm_name(arm) -> str:
    k, c = arm
    return f"{k} digits" if c is None else f"{k} digits, {c} carr{'y' if c == 1 else 'ies'}"


def proposer_reward(rate: float, how: str) -> float:
    """"fail": the share of the solver's samples that are wrong. "learnable": the same, except
    0 when the solver never succeeds, as in the proposer reward of Absolute Zero."""
    if how == "learnable" and rate == 0:
        return 0.0
    return 1 - rate


def selfplay(how: str = "fail", seed: int = 1, rounds: int = 300, n: int = 16, k: int = 4,
             warm: int = 500, lr: float = 0.5, every: int = 25, solver_lr: float = 2e-4,
             keep: int = 512) -> dict:
    """The solver starts from `warm` supervised updates on 3-digit sums. Each round the
    proposer, a softmax over ARMS, draws one arm; the solver samples k replies to n sums of
    that shape; the proposer's reward is the mean of proposer_reward over the n sums, and a
    REINFORCE step with a running baseline moves its logits. The solver's replies that the
    grader passed join a buffer of the last `keep`, and the solver takes one supervised
    update, at `solver_lr`, on 32 drawn from it (rejection sampling: it never sees an answer
    it did not write). Every `every` rounds: the proposer's probabilities and the solver's
    held-out score on each arm; each round: the arm, the proposer's reward and the number of
    the solver's replies that passed."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    model = pocket_model(TOK, T=BLOCK, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    warmup = pool(3, seed=seed)
    for _ in range(warm):
        pick = torch.randint(len(warmup), (32,), generator=g).tolist()
        loss = _loss(model, [warmup[i] for i in pick])[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
    from collections import deque

    for group in opt.param_groups:
        group["lr"] = solver_lr
    logits, base, rows, buffer = torch.zeros(len(ARMS)), 0.0, [], deque(maxlen=keep)
    test = {a: shaped(100, a[0], a[1], random.Random(7), "test") for a in ARMS}
    for r in range(rounds + 1):
        if r % every == 0:
            model.eval()
            rows.append({"round": r, "probs": logits.softmax(0).tolist(),
                         "solved": [solved(model, test[a]) for a in ARMS], "rewards": []})
            model.train()
            if r == rounds:
                break
        probs = logits.softmax(0)
        arm = torch.multinomial(probs, 1, generator=g).item()
        batch = shaped(n, *ARMS[arm], rng)
        model.eval()
        texts = sample_texts(model, [t.prompt for t in batch], k=k, seed=rng.randrange(10**9))
        model.train()
        rates = [sum(grade_add(t, x) for x in texts[i * k:(i + 1) * k]) / k
                 for i, t in enumerate(batch)]
        reward = sum(proposer_reward(x, how) for x in rates) / n
        grad = -probs
        grad[arm] += 1
        logits += lr * (reward - base) * grad
        base = 0.9 * base + 0.1 * reward
        right = [(t.prompt, x) for i, t in enumerate(batch)
                 for x in texts[i * k:(i + 1) * k] if grade_add(t, x)]
        buffer.extend(right)
        if len(buffer) >= 32:
            loss = _loss(model, rng.sample(list(buffer), 32))[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
        rows[-1]["rewards"].append([arm, round(reward, 4), len(right)])
    return {"arms": [arm_name(a) for a in ARMS], "rows": rows}


selfplay.deps = (carries, shaped, arm_name, proposer_reward, solved, pool, _loss,
                 sample_texts, *_deps())


# What a curriculum's model writes when it moves on.
def switch(seed: int = 1, updates: int = 500, at: tuple = (250, 255, 260, 275, 300, 500),
           n: int = 50) -> dict:
    """The manual curriculum of run(schedule="manual", seed=seed), the same updates in the same
    order, stopped at `updates`. At each update in `at`, for 2 and 3 digits: the share of n
    held-out sums answered right, how many column steps each greedy reply writes, and the
    first reply in full."""
    data = {k: pool(k, seed=seed) for k in LENGTHS}
    model = pocket_model(TOK, T=BLOCK, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g, rng = torch.Generator().manual_seed(seed), random.Random(seed)
    plan = Curriculum([Stage(k, 0.8) for k in LENGTHS])
    rows = []
    model.train()
    for u in range(1, updates + 1):
        k = plan.length(rng)
        pick = torch.randint(len(data[k]), (32,), generator=g).tolist()
        loss = _loss(model, [data[k][i] for i in pick])[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        if u % 50 == 0:
            now = plan.stages[plan.at].length
            plan.update({now: solved(model, tasks(100, now, 7, "test"))})
        if u in at:
            row = {"update": u, "stage": plan.stages[plan.at].length}
            for length in (2, 3):
                batch = tasks(n, length, 7, "test")
                texts = answer_all(model, [t.prompt for t in batch], max_new=BLOCK)
                row[str(length)] = {"right": sum(map(grade_add, batch, texts)) / n,
                                    "steps": [x.count(";") for x in texts],
                                    "example": batch[0].prompt + texts[0]}
            rows.append(row)
        model.train()
    return {"rows": rows}


switch.deps = _deps()
