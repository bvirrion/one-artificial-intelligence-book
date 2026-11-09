"""Scaling laws on a laptop (Book 6, Part III): the grid of runs, each run once, and the laws fitted to them.

    python -m lab.scaling --grid core          run every point of a grid that is not in the cache, one at a time
    python -m lab.scaling --grid core --list   print the grid's results from the cache, running nothing

A grid point is one training run with the book's update (lab.run.pretrain's, bit for bit) and a recipe scaled with
the run: its own cosine over its own length, the book's warmup of 100 updates (5 % of the run when that is longer),
a floor of a tenth, and the book's peak of 8e-3 up to G3's width, divided by the width beyond it (8e-3 x 64/d).
T and B are fixed so that D, the tokens seen, is the only clock.
Built in ch. 18 (GridPoint, run_point, fit_law, Law); later chapters of Part III add to it.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares
from torch import nn

from lab.accounting import flops, parameters
from lab.base_model import domain_losses, full_loss
from lab.chat import MERGES
from lab.corpus import DATA, batch
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.run import RunConfig, _corpus, param_groups
from lab.runcache import PINNED, atomic_json, cache_dir, cached_run, fingerprint

TIERS = {"G1": (32, 2, 1), "G2": (48, 4, 2), "G3": (64, 4, 2), "G4": (96, 6, 3), "G5": (128, 8, 4)}  # d, heads, blocks
LOOP = "ch18-v2"  # changes when the training loop below changes, and with it every cache key


@dataclass(frozen=True)
class GridPoint:
    """One run of a grid: a model (d, heads, blocks), a length in tokens seen, and the recipe that goes with them.
    evals lists token counts, inside the run, at which the full validation loss is also scored."""
    d: int
    heads: int
    blocks: int
    tokens: int
    seed: int = 1
    block_size: int = 64
    batch: int = 16
    peak: float | None = None  # None: 8e-3, times 64/d past d = 64
    warmup: int | None = None  # None: 100 updates, or 5 % of the run when that is longer
    corpus: str = "base"
    evals: tuple[int, ...] = field(default=())

    @classmethod
    def tier(cls, name: str, tokens: int, **kw) -> "GridPoint":
        d, heads, blocks = TIERS[name]
        return cls(d, heads, blocks, tokens, **kw)

    @property
    def name(self) -> str:
        sizes = {v: k for k, v in TIERS.items()}
        return sizes.get((self.d, self.heads, self.blocks), f"d{self.d}h{self.heads}N{self.blocks}")

    @property
    def steps(self) -> int:
        return self.tokens // (self.batch * self.block_size)

    def config(self) -> RunConfig:
        """The point as a run of lab.run: the same fields, so pretrain(point.config(), ...) trains the same weights."""
        peak = 8e-3 * min(1.0, 64 / self.d) if self.peak is None else self.peak
        return RunConfig(self.corpus, self.d, self.heads, self.blocks, self.block_size, self.batch, self.steps, peak,
                         warmup=self.warmup or max(100, round(0.05 * self.steps)), seed=self.seed)


def train_point(point: GridPoint) -> dict:
    """Train one point in this process and return its result. The update is lab.run.pretrain's, without the log,
    the evaluation hook and the checkpoints, none of which touches the weights or the data order."""
    cfg = point.config()
    corpus = _corpus(cfg.corpus)
    torch.manual_seed(cfg.seed)
    model = GPT(GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size))
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.peak)
    data = torch.Generator().manual_seed(cfg.seed)
    per_update = cfg.batch * cfg.block_size
    at = {tokens // per_update: tokens for tokens in point.evals}
    curve, losses = {}, []
    began = time.perf_counter()
    for step in range(cfg.steps):
        lr = cfg.lr(step)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, cfg.block_size, cfg.batch, data)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        losses.append(loss.item())
        if step + 1 in at:
            with torch.no_grad():
                curve[str(at[step + 1])] = full_loss(model.eval(), corpus.val)
            model.train()
    seconds = time.perf_counter() - began
    with torch.no_grad():
        model.eval()
        held_out, by_domain = full_loss(model, corpus.val), domain_losses(model, corpus)
    embedding = model.token.weight.numel() + model.position.weight.numel() + model.head.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    return {"point": asdict(point), "name": point.name, "config": asdict(cfg), "digest": digest(model),
            "parameters": total, "non_embedding": total - embedding, "tokens_seen": cfg.steps * per_update,
            "updates": cfg.steps, "held_out": held_out, "by_domain": by_domain,
            "train": float(np.mean(losses[-max(1, cfg.steps // 10):])), "curve": curve, "seconds": seconds}


def _key(point: GridPoint) -> str:
    lab = Path(__file__).parent
    return fingerprint(DATA / "one_course_corpus.txt.xz", DATA / "one_course_corpus.index.tsv", MERGES,
                       *(lab / f for f in ("gpt.py", "corpus.py", "schedules.py", "run.py", "base_model.py")),
                       LOOP, asdict(point), asdict(point.config()), PINNED, torch.__version__)


def run_point(point: GridPoint, cache: bool = True) -> dict:
    """The result of one point: from .lab-cache/scaling/ if it is there, else trained once in a pinned subprocess
    that writes nothing to the caller's output. cache=False trains in this process and stores nothing."""
    if not cache:
        return train_point(point)
    (cache_dir() / "scaling").mkdir(parents=True, exist_ok=True)
    stem = f"scaling/{point.name}-{point.tokens}-{_key(point)}"
    command = [sys.executable, "-m", "lab.scaling", "--point", json.dumps(asdict(point)), "--out",
               str(cache_dir() / f"{stem}.json")]
    path = cached_run(stem, command, outputs=(".json",)) / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf8"))


def is_cached(point: GridPoint) -> bool:
    return (cache_dir() / "scaling" / f"{point.name}-{point.tokens}-{_key(point)}.json").exists()


D = (2**18, 2**20, 2**22)  # 262,144, 1,048,576 and 4,194,304 tokens: 256, 1,024 and 4,096 updates of 1,024 tokens
GRIDS = {
    # ch. 18: three sizes at three lengths; the longest runs also score the lengths in between
    "core": [GridPoint.tier(t, n, evals=tuple(e for e in (2**18, 2**19, 2**20, 2**21) if e < n))
             for t in ("G1", "G3", "G4") for n in D],
    # ch. 18: the other two sizes at the two shorter lengths, and two more seeds of G3
    "extra": [GridPoint.tier(t, n) for t in ("G2", "G5") for n in D[:2]]
             + [GridPoint.tier("G3", D[1], seed=s) for s in (2, 3)],
    # ch. 18: the longest runs again with four times the batch, so a quarter of the updates
    "batch": [GridPoint.tier(t, D[2], batch=64) for t in ("G1", "G3", "G4")],
    # ch. 18: the first grid's warmup, 5 % of the run, on three seeds of G3
    "warmup": [GridPoint.tier("G3", D[1], seed=s, warmup=51) for s in (1, 2, 3)],
}


@dataclass
class Law:
    """A fitted law: its form, its parameters by name, and how well it fits the rows it was fitted to (rmse in
    nats per token, on the loss itself)."""
    form: str
    params: dict
    rmse: float
    n: int
    status: str = ""

    def predict(self, P, D):
        P, D, p = np.asarray(P, float), np.asarray(D, float), self.params
        if self.form == "hoffmann":
            out = p["E"] + p["A"] * P ** -p["a"] + p["B"] * D ** -p["b"]
        elif self.form == "kaplan":
            out = ((p["Pc"] / P) ** (p["aP"] / p["aD"]) + p["Dc"] / D) ** p["aD"]
        elif self.form == "line":
            out = np.exp(p["c"]) * P ** -p["a"] * D ** -p["b"]
        else:
            raise ValueError(f"unknown form {self.form!r}")
        return float(out) if out.ndim == 0 else out


FORMS = {
    # name: (parameter names, start, lower bounds, upper bounds); A, B, Pc, Dc are fitted as their logs
    "hoffmann": (("E", "logA", "a", "logB", "b"), (1.0, 5.0, 0.3, 5.0, 0.3), (0, -20, 0, -20, 0), (None, 40, 2, 40, 2)),
    "kaplan": (("logPc", "aP", "logDc", "aD"), (10.0, 0.1, 15.0, 0.1), (-20, 1e-3, -20, 1e-3), (60, 2, 60, 2)),
    "line": (("c", "a", "b"), (2.0, 0.05, 0.05), (-20, -2, -2), (20, 2, 2)),
}


def _params(form: str, x) -> dict:
    names = FORMS[form][0]
    p = dict(zip(names, map(float, x), strict=True))
    for k in [k for k in p if k.startswith("log")]:
        p[k[3:]] = math.exp(p.pop(k))
    return p


def fit_law(rows, form: str = "hoffmann", bounds: bool = True, start=None) -> Law:
    """Least squares on the loss of rows (dicts with parameters, tokens_seen and held_out, as run_point returns).
    The bounds keep exponents in [0, 2] and the floor in [0, min loss]; bounds=False fits without them. "line" is a
    straight line in log-log axes, with no floor."""
    P = np.array([r["parameters"] for r in rows], float)
    D = np.array([r["tokens_seen"] for r in rows], float)
    L = np.array([r["held_out"] for r in rows], float)
    names, x0, low, high = FORMS[form]
    x0 = np.array(start if start is not None else x0, float)
    high = [float(L.min()) if (h is None) else h for h in high]

    def residuals(x):
        return Law(form, _params(form, x), 0.0, len(rows)).predict(P, D) - L

    if form == "line":  # linear in its parameters, so solved rather than searched
        X = np.column_stack([np.ones_like(P), -np.log(P), -np.log(D)])
        coef = np.linalg.lstsq(X, np.log(L), rcond=None)[0]
        law = Law(form, dict(zip(names, map(float, coef), strict=True)), 0.0, len(rows), "solved")
    else:
        fit = least_squares(residuals, np.clip(x0, low, high) if bounds else x0,
                            bounds=(low, high) if bounds else (-np.inf, np.inf))
        law = Law(form, _params(form, fit.x), 0.0, len(rows), fit.message)
    law.rmse = float(np.sqrt(np.mean((law.predict(P, D) - L) ** 2)))
    return law


def flops_per_token(point: GridPoint) -> float:
    """Training FLOPs per token seen: lab.accounting's forward pass on one window, three times for the backward."""
    cfg = GPTConfig(528, point.d, point.heads, point.blocks, point.block_size)
    return 3 * flops(cfg, point.block_size)["total"] / point.block_size


def at_budget(d: int, heads: int, blocks: int, budget: float, **kw) -> GridPoint:
    """The point of this shape whose training FLOPs come nearest the budget, in whole updates of 16 windows."""
    per_update = 16 * 64 * flops_per_token(GridPoint(d, heads, blocks, 1024))
    return GridPoint(d, heads, blocks, 1024 * max(1, round(budget / per_update)), **kw)


def compute_optimal(law: Law, budget: float) -> tuple[float, float]:
    """The size P and tokens D that minimise the law's loss at C = 6PD FLOPs, in closed form (ch. 19).
    For the floor form, P = G (C/6)^(b/(a+b)) with G = (aA / bB)^(1/(a+b)); for Kaplan's, P^(r+1) = r Pc^r C / (6 Dc)
    with r = aP/aD. A straight line has no optimum inside: it raises ValueError."""
    p = law.params
    if law.form == "hoffmann":
        G = (p["a"] * p["A"] / (p["b"] * p["B"])) ** (1 / (p["a"] + p["b"]))
        P = G * (budget / 6) ** (p["b"] / (p["a"] + p["b"]))
    elif law.form == "kaplan":
        r = p["aP"] / p["aD"]
        P = (r * p["Pc"] ** r * budget / (6 * p["Dc"])) ** (1 / (r + 1))
    else:
        raise ValueError(f"the {law.form} form has no optimum at a fixed budget: its loss falls on one side forever")
    return P, budget / (6 * P)


def isoflop_minimum(rows, budget: float) -> tuple[float, float, float]:
    """The optimum of one budget's runs (ch. 19): a parabola in ln P through the lowest run and its two neighbours
    in size, and its minimum (P, D, loss), with D the tokens the budget buys at P, the FLOPs a token interpolated
    in log-log axes between the runs' shapes."""
    rows = sorted(rows, key=lambda r: r["parameters"])
    i = min(max(int(np.argmin([r["held_out"] for r in rows])), 1), len(rows) - 2)
    x = np.log([r["parameters"] for r in rows[i - 1:i + 2]])
    c2, c1, c0 = np.polyfit(x, [r["held_out"] for r in rows[i - 1:i + 2]], 2)
    P = float(np.exp(-c1 / (2 * c2)))
    per_token = [flops_per_token(GridPoint(**{**r["point"], "evals": ()})) for r in rows]
    f = np.exp(np.interp(np.log(P), np.log([r["parameters"] for r in rows]), np.log(per_token)))
    return P, float(budget / f), float(c0 - c1**2 / (4 * c2))


C1 = 3 * flops(GPTConfig(528, 64, 4, 2, 64), 64, 16)["total"] * 1024  # G3 on 2**20 tokens: 9.52e11 FLOPs
SPLITS = ((24, 2, 1), TIERS["G1"], (40, 2, 2), TIERS["G2"], TIERS["G3"], TIERS["G4"], TIERS["G5"])


def _scored(d, heads, blocks, budget, *extra):
    """A budget's point that also scores the grid's usual lengths below its own, and any extra token counts."""
    n = at_budget(d, heads, blocks, budget).tokens
    return at_budget(d, heads, blocks, budget, evals=tuple(sorted(
        {e for e in (2**18, 2**19, 2**20, 2**21) if e < n} | set(extra))))


# ch. 19: seven sizes at the budget of G3 on 1,048,576 tokens, each with the tokens the budget leaves it
GRIDS["budget"] = [_scored(*s, C1) for s in SPLITS]
# ch. 19: the five tiers at four times that budget, each also scored at the tokens the first budget gave it
GRIDS["budget4"] = [_scored(*TIERS[t], 4 * C1, at_budget(*TIERS[t], C1).tokens) for t in TIERS]
# ch. 19: two more seeds of the lowest run of the first budget and of its two neighbours
GRIDS["budget_seeds"] = [replace(_scored(*s, C1), seed=k) for s in SPLITS[1:4] for k in (2, 3)]


# ch. 20: two more seeds of the core grid's runs past 262,144 tokens (G3 on 2**20 already has them, in "extra")
GRIDS["seeds"] = [replace(p, seed=k) for p in GRIDS["core"] if p.tokens > 2**18 and p != GridPoint.tier(
    "G3", 2**20, evals=(2**18, 2**19)) for k in (2, 3)]
# ch. 20: the next run its fit chose, the run nearest the target that is not the target
GRIDS["next"] = [GridPoint.tier("G5", 2**21, evals=(2**18, 2**19, 2**20))]


def pool() -> list[dict]:
    """Every run of the recipe so far past 262,144 tokens, one per size and length, seed 1 (ch. 20): the runs a law
    of Part III is fitted to."""
    runs = {}
    for name in ("core", "extra", "budget", "budget4"):
        for p in GRIDS[name]:
            if p.seed == 1 and p.tokens > 2**18:
                r = run_point(p)
                runs.setdefault((r["name"], r["tokens_seen"]), r)
    return sorted(runs.values(), key=lambda r: (r["parameters"], r["tokens_seen"]))


def size_of(point: GridPoint) -> int:
    """The parameters of a point's model, without building it."""
    return parameters(GPTConfig(528, point.d, point.heads, point.blocks, point.block_size))["total"]


STARTS = [(E, la, a, lb, b) for E in (0.0, 1.0, 2.0) for la in (2.0, 8.0) for a in (0.1, 0.5, 1.0)
          for lb in (2.0, 8.0) for b in (0.1, 0.5, 1.0)]  # 108 starting points for the floor form


def fit_best(rows, form: str = "hoffmann", starts=None) -> Law:
    """fit_law from many starting points, keeping the lowest error: the floor form has local minima."""
    starts = starts if starts is not None else (STARTS if form == "hoffmann" else [None])
    return min((fit_law(rows, form, start=s) for s in starts), key=lambda law: law.rmse)


@dataclass
class LawSamples:
    """Laws refitted to resamples of the runs: their spread is the law's uncertainty."""
    form: str
    laws: list

    def param(self, name: str) -> np.ndarray:
        return np.array([law.params[name] for law in self.laws])

    def predict(self, P, D) -> np.ndarray:
        return np.array([law.predict(P, D) for law in self.laws])

    def interval(self, P, D, level: float = 0.9) -> tuple[float, float]:
        tail = 50 * (1 - level)
        lo, hi = np.percentile(self.predict(P, D), [tail, 100 - tail])
        return float(lo), float(hi)


def bootstrap_law(rows, form: str = "hoffmann", n: int = 1000, seed: int = 0) -> LawSamples:
    """Resample the runs with replacement n times and refit each resample, from the full fit and from the default
    start, keeping the better of the two."""
    full = fit_best(rows, form)
    start = [full.params[k] if k in full.params else math.log(full.params[k[3:]]) for k in FORMS[form][0]]
    rng = np.random.default_rng(seed)
    laws = []
    for _ in range(n):
        sample = [rows[i] for i in rng.integers(0, len(rows), len(rows))]
        laws.append(min((fit_law(sample, form, start=s) for s in (start, None)), key=lambda law: law.rmse))
    return LawSamples(form, laws)


def loo_error(rows, form: str = "hoffmann") -> float:
    """The root mean square error of predicting each run from a law fitted to all the others."""
    errors = []
    for i, r in enumerate(rows):
        law = fit_best(rows[:i] + rows[i + 1:], form)
        errors.append(law.predict(r["parameters"], r["tokens_seen"]) - r["held_out"])
    return float(np.sqrt(np.mean(np.square(errors))))


def next_run(rows, candidates, target, form: str = "hoffmann", noise: float = 0.02, n: int = 300, seed: int = 0):
    """The candidate GridPoint whose result would most narrow the prediction at target (P, D), to first order:
    over bootstrap laws, the variance at target explained by the candidate, cov^2 / (var + noise^2). Returns the
    point, the expected reduction for each candidate, and the variance at target before any of them."""
    samples = bootstrap_law(rows, form, n, seed)
    t = samples.predict(*target)
    gains = []
    for point in candidates:
        c = samples.predict(size_of(point), point.tokens)
        gains.append(np.cov(t, c)[0, 1] ** 2 / (np.var(c, ddof=1) + noise**2))
    return candidates[int(np.argmax(gains))], [float(g) for g in gains], float(np.var(t, ddof=1))


# ch. 21: a change to the model at any point of the grid, and a table of changes against sizes
def train_change(point: GridPoint, change: dict) -> dict:
    """train_point with the model lab.modern builds for the change (norm, ff, tie, ff_mult). ModernGPT builds the
    lab's GPT first and replaces parts after, so the rest of the model starts from the plain run's weights."""
    from lab.modern import ModernConfig, ModernGPT
    global GPT
    plain, GPT = GPT, lambda cfg: ModernGPT(ModernConfig(**{**asdict(cfg), **change}))
    try:
        return train_point(point)
    finally:
        GPT = plain


def run_change(point: GridPoint, change: dict) -> dict:
    """The cached result of a point with a change to its model; with no change, run_point's own run."""
    if not change:
        return run_point(point)
    (cache_dir() / "scaling").mkdir(parents=True, exist_ok=True)
    key = fingerprint(_key(point), sorted(change.items()), Path(__file__).parent / "modern.py")
    stem = f"scaling/{point.name}-{point.tokens}-change-{key}"
    command = [sys.executable, "-m", "lab.scaling", "--point", json.dumps(asdict(point)), "--change",
               json.dumps(change), "--out", str(cache_dir() / f"{stem}.json")]
    path = cached_run(stem, command, outputs=(".json",)) / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf8"))


def effect_table(changes: dict, points: list, seeds: dict) -> dict:
    """For each change (name: (change to the model, change to the point)) and each point, the change's effect on
    the held-out loss seed by seed: the changed run minus the plain run of the same seed, which shares its batches
    and, where the shapes allow, its initial weights. seeds maps a point's name to the seeds it is run with."""
    table = {}
    for name, (model, recipe) in changes.items():
        for p in points:
            for s in seeds[p.name]:
                plain = replace(p, seed=s)
                effect = run_change(recipe(plain), model)["held_out"] - run_point(plain)["held_out"]
                table.setdefault(name, {}).setdefault(p.name, []).append(effect)
    return table

# ch. 21: three sizes at about ten tokens a parameter (G4's point is the core grid's), and what is varied on them
LADDER = [GridPoint.tier("G1", 2**19), GridPoint.tier("G3", 2**21),
          GridPoint.tier("G4", 2**22, evals=(2**18, 2**19, 2**20, 2**21))]
GRIDS["ladder"] = [replace(p, seed=s) for p in LADDER for s in (1, 2)]
GRIDS["peaks"] = [p if lr == p.config().peak else replace(p, peak=lr) for p in LADDER
                  for lr in (2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)]
GRIDS["shapes"] = [GridPoint(d, h, n, tokens) for (d, h, n), tokens in
                   (((48, 4, 4), 2**21), ((80, 4, 1), 2**21), ((72, 6, 6), 2**22), ((112, 8, 2), 2**22))]
CHANGES = {  # name: (change to the model, change to the point)
    "tied head": ({"tie": True}, lambda p: p),
    "RMSNorm": ({"norm": "rms"}, lambda p: p),
    "feed-forward x8": ({"ff_mult": 8}, lambda p: p),
    "twice the heads": ({}, lambda p: replace(p, heads=2 * p.heads)),
    "no warmup": ({}, lambda p: replace(p, warmup=1)),
}

# ch. 22: the same run on a changed training set: fewer unique tokens, junk in place of text, near copies, a filter
PIECE = 1024  # tokens: the train documents cut into pieces of this length, the unit a recipe takes, replaces or drops
RECIPE = {"unique": None, "junk": None, "share": 0.0, "near": 0.0, "filter": False, "data_seed": 0}
JUNK = ("random", "salad", "spam")
DATA_LOOP = "ch22-v1"  # changes when make_train changes, and with it every data run's cache key


def junk_piece(kind: str, n: int, tok, rng, clean: list) -> torch.Tensor:
    """n tokens of junk: random ids of ordinary tokens, the words of a clean piece in random order, or spam pages
    from the generated crawl's own generator."""
    from lab.crawl import _junk_text
    if kind == "random":
        return torch.tensor([rng.randrange(512) for _ in range(n)])
    ids = []
    while len(ids) < n:
        if kind == "salad":
            words = tok.decode(rng.choice(clean).tolist()).split()
            rng.shuffle(words)
            ids += tok.encode(" ".join(words) + "\n\n")
        else:
            ids += tok.encode(_junk_text(kind, rng, []) + "\n\n")
    return torch.tensor(ids[:n])


def quality_keep(texts: list[str]) -> list[bool]:
    """The pipeline's quality stage for English (ch. 9): its threshold rules, then the character model of the
    corpus's validation documents, with its margin above the median of the English reference paragraphs."""
    import statistics

    from lab.corpus import load_documents, load_language
    from lab.pipeline import PipelineConfig
    from lab.quality import CharNgram, QualityFilter
    cfg = PipelineConfig()
    rules = QualityFilter({name: (low, high) for name, low, high in cfg.quality})
    table = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
    reference = [t for t in load_language("en").split("\n\n")[378:] if t]
    limit = statistics.median(table.bits_per_char(t) for t in reference) + cfg.perplexity_margin
    return [rules.keep(t)[0] and table.bits_per_char(t) <= limit for t in texts]


def make_train(corpus, recipe: dict) -> tuple[torch.Tensor, dict]:
    """The training tokens a recipe makes from the train split, and their make-up in tokens. Pieces are taken in a
    random order until `unique` tokens are in; then a share of the pieces is replaced by junk of one kind and a
    share `near` by copies of other clean pieces with 3 % of their tokens changed; `filter` drops the pieces that
    quality_keep rejects."""
    import random
    r = {**RECIPE, **recipe}
    rng = random.Random(f"data-{r['data_seed']}")
    pieces = [corpus.train[a : min(a + PIECE, s.end)] for s in corpus.domains if s.split == "train"
              for a in range(s.start, s.end, PIECE)]
    rng.shuffle(pieces)
    if r["unique"]:
        taken, total = [], 0
        while total < r["unique"]:
            taken.append(pieces[len(taken)][: r["unique"] - total])
            total += len(taken[-1])
        pieces = taken
    n_junk, n_near = round(r["share"] * len(pieces)), round(r["near"] * len(pieces))
    slots = rng.sample(range(len(pieces)), n_junk + n_near)
    clean = [p for i, p in enumerate(pieces) if i not in set(slots)]
    kinds = ["clean"] * len(pieces)
    for i in slots[:n_junk]:
        pieces[i], kinds[i] = junk_piece(r["junk"], len(pieces[i]), corpus.tok, rng, clean), "junk"
    for i in slots[n_junk:]:
        copy = rng.choice(clean).clone()
        for j in rng.sample(range(len(copy)), len(copy) * 3 // 100):
            copy[j] = rng.randrange(512)
        pieces[i], kinds[i] = copy, "near"
    keep = quality_keep([corpus.tok.decode(p.tolist()) for p in pieces]) if r["filter"] else [True] * len(pieces)
    made = {f"{'kept' if k else 'removed'} {kind}": 0 for kind in ("clean", "junk", "near") for k in (True, False)}
    for p, kind, k in zip(pieces, kinds, keep, strict=True):
        made[f"{'kept' if k else 'removed'} {kind}"] += len(p)
    return torch.cat([p for p, k in zip(pieces, keep, strict=True) if k]), made


def train_data(point: GridPoint, recipe: dict) -> dict:
    """train_point on a recipe's training tokens, the validation split untouched. The result adds the data's make-up
    and, under junk_loss, the loss on 64 pieces of each kind of junk made from a seed no recipe uses."""
    import random
    global _corpus, domain_losses
    plain = _corpus, domain_losses
    corpus = _corpus(point.corpus)
    train, made = make_train(corpus, recipe)
    rng = random.Random("junk-validation")
    val = [corpus.val[a : a + PIECE] for a in range(0, len(corpus.val) - PIECE, PIECE)]
    tests = {k: torch.cat([junk_piece(k, PIECE, corpus.tok, rng, val) for _ in range(64)]) for k in JUNK}
    _corpus = lambda name: replace(corpus, train=train)  # noqa: E731
    domain_losses = lambda model, c: {**plain[1](model, c), **{f"junk {k}": full_loss(model, v)  # noqa: E731
                                                               for k, v in tests.items()}}
    try:
        result = train_point(point)
    finally:
        _corpus, domain_losses = plain
    result["junk_loss"] = {k: result["by_domain"].pop(f"junk {k}") for k in JUNK}
    return {**result, "data": made, "recipe": {**RECIPE, **recipe}}


def run_data(point: GridPoint, recipe: dict) -> dict:
    """The cached result of a point trained on a recipe's data."""
    r = {**RECIPE, **recipe}
    (cache_dir() / "scaling").mkdir(parents=True, exist_ok=True)
    lab = Path(__file__).parent
    key = fingerprint(_key(point), sorted(r.items()), DATA_LOOP, *(lab / f for f in ("quality.py", "crawl.py",
                                                                                      "pipeline.py")))
    stem = f"scaling/{point.name}-{point.tokens}-data-{key}"
    command = [sys.executable, "-m", "lab.scaling", "--point", json.dumps(asdict(point)), "--data", json.dumps(r),
               "--out", str(cache_dir() / f"{stem}.json")]
    path = cached_run(stem, command, outputs=(".json",)) / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf8"))


# ch. 23: what a doubling of compute buys, a run's end projected from its middle, and behaviour beside the loss
def budget_of(r: dict) -> float:
    """A run's compute in the laws' convention, C = 6PD (ch. 19), so that runs and laws share one axis."""
    return 6.0 * r["parameters"] * r["tokens_seen"]


def frontier(rows) -> list[dict]:
    """The runs that no cheaper run beats, in order of compute: the best loss bought so far at each budget."""
    best, out = math.inf, []
    for r in sorted(rows, key=budget_of):
        if r["held_out"] < best:
            best = r["held_out"]
            out.append(r)
    return out


def marginal_value(samples: LawSamples, budgets) -> list[dict]:
    """For each budget C, under every resampled law: the compute-optimal loss at C, and the loss that doubling C to
    2C buys, as a median and a 90 % interval over the resamples."""
    out = []
    for C in budgets:
        at, gain = [], []
        for law in samples.laws:
            L1, L2 = (float(law.predict(*compute_optimal(law, c))) for c in (C, 2 * C))
            at.append(L1)
            gain.append(L1 - L2)
        lo, mid, hi = np.percentile(gain, [5, 50, 95])
        out.append({"budget": C, "loss": float(np.median(at)), "gain": float(mid), "low": float(lo),
                    "high": float(hi)})
    return out


def project_final(curve: dict, tokens: int, reference: dict) -> float:
    """A run's final held-out loss projected from its in-run scores (curve: tokens -> loss): from its last score, at
    a fraction f of its run, minus what the reference run, a finished run of the same schedule, still gained from f
    to its end, counted in units of what each gained over the doubling from f/2 to f. Needs a score at or below
    f/2; on cosine runs the ratio is about the same at every size by half-way, not before."""
    def score(points: dict, at: float) -> float:
        xs = sorted((int(t), v) for t, v in points.items())
        if at < xs[0][0]:
            raise ValueError(f"no score at or before {at:,.0f} tokens to measure the last doubling from")
        return float(np.interp(np.log(at), np.log([t for t, _ in xs]), [v for _, v in xs]))

    last = max(map(int, curve))
    gain = score(curve, last / 2) - curve[str(last)]
    T = reference["tokens_seen"]
    ref = {**reference["curve"], str(T): reference["held_out"]}
    f = last / tokens
    ratio = (score(ref, f * T) - reference["held_out"]) / (score(ref, f * T / 2) - score(ref, f * T))
    return float(curve[str(last)] - ratio * gain)


def behaviour(model, corpus) -> dict:
    """Two measures of what a model does rather than what it scores, on the validation split, greedy and with no
    randomness: the share of 400 next words it completes exactly from 63 tokens of context, and the share of
    repeated token 4-grams in 96 tokens it writes after each of 20 prompts of 32 tokens."""
    from lab.sampling import generate
    val, tok = corpus.val, corpus.tok
    starts = [i for i in range(64, len(val) - 8) if tok.decode([int(val[i])])[:1] == " "]
    picks = starts[:: len(starts) // 400][:400]
    context = torch.stack([val[i - 63 : i] for i in picks])
    written = generate(model, context, 8, temperature=0)[:, 63:]
    first = [(tok.decode(w.tolist()).split() or [""])[0] for w in written]
    truth = [tok.decode(val[i : i + 8].tolist()).split()[0] for i in picks]
    prompts = torch.stack([val[i : i + 32] for i in range(0, 20 * 2048, 2048)])
    text = generate(model, prompts, 96, temperature=0)[:, 32:].tolist()
    grams = [[tuple(t[j : j + 4]) for j in range(len(t) - 3)] for t in text]
    repeats = sum(len(g) - len(set(g)) for g in grams) / sum(len(g) for g in grams)
    return {"next word": sum(a == b for a, b in zip(first, truth, strict=True)) / len(picks), "repeats": repeats}


def train_behaviour(point: GridPoint) -> dict:
    """train_point, then behaviour() on the trained model: the update and the data order are train_point's."""
    global domain_losses
    plain = domain_losses
    domain_losses = lambda model, c: {**plain(model, c), "behaviour": behaviour(model, c)}  # noqa: E731
    try:
        result = train_point(point)
    finally:
        domain_losses = plain
    result["behaviour"] = result["by_domain"].pop("behaviour")
    return result


def run_behaviour(point: GridPoint) -> dict:
    """The cached result of train_behaviour; the key adds lab.sampling to the point's own."""
    (cache_dir() / "scaling").mkdir(parents=True, exist_ok=True)
    key = fingerprint(_key(point), "behaviour-v1", Path(__file__).parent / "sampling.py")
    stem = f"scaling/{point.name}-{point.tokens}-behaviour-{key}"
    command = [sys.executable, "-m", "lab.scaling", "--point", json.dumps(asdict(point)), "--behaviour", "--out",
               str(cache_dir() / f"{stem}.json")]
    path = cached_run(stem, command, outputs=(".json",)) / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf8"))


# ch. 23: G3 and G4 on twice the core grid's longest runs, and the core runs measured for behaviour as well
GRIDS["longer"] = [GridPoint.tier(t, 2**23, evals=(2**18, 2**19, 2**20, 2**21, 2**22)) for t in ("G3", "G4")]
GRIDS["behaviour"] = [p for p in GRIDS["core"] if p.tokens > 2**18]
# ch. 23: a third budget, sixteen times the first, on the three tiers around where its optimum should fall
GRIDS["budget16"] = [_scored(*TIERS[t], 16 * C1, at_budget(*TIERS[t], 4 * C1).tokens) for t in ("G3", "G4", "G5")]


# ch. 21, added: the maximal update parametrisation (Yang et al. 2022, Table 8) against the lab's, across width
BASE = 32  # the width at which the two parametrisations are the same model


def mup_model(cfg: GPTConfig, base: int = BASE) -> tuple[GPT, dict]:
    """The lab's GPT in muP relative to width base: hidden matrices drawn with a variance that shrinks as 1/width,
    attention logits divided by d_h rather than its square root (up to the base's constant), the head's logits
    divided by width/base. Returns the model and the Adam learning-rate multiplier of each hidden matrix, base/width;
    every other parameter keeps the master rate. At width base it is the lab's GPT, bit for bit."""
    m = cfg.d / base
    model = GPT(cfg)
    hidden = []
    for block in model.blocks:
        att = block.attention
        for linear in (att.query, att.key, att.value, att.out, block.feed_forward[0], block.feed_forward[2]):
            if m != 1:
                nn.init.normal_(linear.weight, std=0.02 / m**0.5)
            hidden.append(linear.weight)
        c = (base // cfg.heads / att.head_d) ** 0.5  # queries times c: scores / sqrt(d_h) become scores / d_h
        att.query.register_forward_hook(lambda module, inputs, out, c=c: out * c)
    model.forward = lambda ids: model.head(model.features(ids)) / m
    return model, {id(p): 1 / m for p in hidden}


def train_width(point: GridPoint, mup: bool) -> dict:
    """train_point's update and data order with each parameter group's rate scaled by its multiplier: the lab's
    parametrisation (every multiplier 1) or muP. The peak of the point is the master rate."""
    cfg = point.config()
    corpus = _corpus(cfg.corpus)
    torch.manual_seed(cfg.seed)
    shape = GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size)
    model, mult = mup_model(shape) if mup else (GPT(shape), {})
    groups = []
    for g in param_groups(model, cfg.weight_decay):
        for k in sorted({mult.get(id(p), 1.0) for p in g["params"]}):
            groups.append({**g, "params": [p for p in g["params"] if mult.get(id(p), 1.0) == k], "mult": k})
    opt = torch.optim.AdamW(groups, lr=cfg.peak)
    data = torch.Generator().manual_seed(cfg.seed)
    began = time.perf_counter()
    for step in range(cfg.steps):
        lr = cfg.lr(step)
        for group in opt.param_groups:
            group["lr"] = lr * group["mult"]
        x, y = batch(corpus.train, cfg.block_size, cfg.batch, data)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
    with torch.no_grad():
        held_out = full_loss(model.eval(), corpus.val)
    return {"point": asdict(point), "mup": mup, "held_out": held_out, "digest": digest(model),
            "parameters": sum(p.numel() for p in model.parameters()), "seconds": time.perf_counter() - began}


def run_width(point: GridPoint, mup: bool) -> dict:
    """The cached result of train_width; at the base width muP is the lab's run and shares its cache entry."""
    mup = mup and point.d != BASE
    (cache_dir() / "scaling").mkdir(parents=True, exist_ok=True)
    key = fingerprint(_key(point), "width-v1", "mup" if mup else "sp")
    stem = f"scaling/{point.name}-{point.tokens}-width-{key}"
    command = [sys.executable, "-m", "lab.scaling", "--point", json.dumps(asdict(point)), "--width",
               "mup" if mup else "sp", "--out", str(cache_dir() / f"{stem}.json")]
    path = cached_run(stem, command, outputs=(".json",)) / f"{stem}.json"
    return json.loads(path.read_text(encoding="utf8"))


WIDTHS, MASTER = (32, 64, 128, 256), (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2)  # two blocks, four heads


# ch. 26: a prediction on the record, and its score
@dataclass
class Prediction:
    """A prediction of one quantity of one run: a point, an interval at a level, the rival predictions it is tested
    against, the plan of the run, and the runs it was fitted to. It is written once, with the time inside it and its
    sha256 beside it, before the run begins; score() refuses one written after the run began or changed since."""
    target: dict
    quantity: str
    point: float
    low: float
    high: float
    level: float = 0.9
    rivals: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    fitted_on: list = field(default_factory=list)
    written: float = 0.0

    def write(self, path) -> str:
        """Write the prediction and its sha256 beside it, once; return the hash."""
        import hashlib
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"{path} exists: a prediction is written once")
        self.written = time.time()
        text = json.dumps(asdict(self), indent=1, sort_keys=True)
        path.write_text(text, encoding="utf8")
        sha = hashlib.sha256(text.encode()).hexdigest()
        path.with_suffix(".sha256").write_text(sha + "\n", encoding="utf8")
        return sha

    @classmethod
    def read(cls, path) -> "Prediction":
        """The prediction in path, if its bytes still have the hash written beside them."""
        import hashlib
        path = Path(path)
        text = path.read_text(encoding="utf8")
        if hashlib.sha256(text.encode()).hexdigest() != path.with_suffix(".sha256").read_text(encoding="utf8").strip():
            raise ValueError(f"{path} is not the file that was hashed")
        return cls(**json.loads(text))


def interval_score(low: float, high: float, y: float, level: float = 0.9) -> float:
    """Gneiting and Raftery's interval score (2007, eq. 43) of a central interval at `level` when y happens: its
    width, plus 2 / alpha times the distance by which y falls outside it. Lower is better; it is proper."""
    alpha = 1 - level
    return (high - low) + 2 / alpha * max(low - y, 0.0) + 2 / alpha * max(y - high, 0.0)


def score(prediction: Prediction, result: dict, started: float, rule: str = "interval") -> dict:
    """Score a prediction against a finished run that began at `started` (seconds since the epoch). Refuses a
    prediction written at or after the start, and any rule but the interval's. Returns the actual value, the error
    (predicted minus actual), whether the interval holds it, the interval score and each rival's error."""
    if prediction.written >= started:
        raise ValueError(f"the prediction was written {prediction.written - started:.0f} s after the run began")
    if rule != "interval":
        raise ValueError(f"unknown rule {rule!r}")
    y = float(result[prediction.quantity])
    return {"actual": y, "error": prediction.point - y, "inside": prediction.low <= y <= prediction.high,
            "score": interval_score(prediction.low, prediction.high, y, prediction.level),
            "rivals": {name: value - y for name, value in prediction.rivals.items()}}


def small_pool(max_params: int, max_tokens: int, grids=("core", "extra", "seeds", "ladder", "budget")) -> list[dict]:
    """Every run of the recipe in these grids, every seed, with at most max_params parameters and past 262,144 but at
    most max_tokens tokens (ch. 26): the runs a prediction outside both ranges is fitted to."""
    keep = [p for name in grids for p in GRIDS[name] if size_of(p) <= max_params and 2**18 < p.tokens <= max_tokens
            and (p.batch, p.block_size, p.peak, p.warmup, p.corpus) == (16, 64, None, None, "base")]
    runs = {(p.name, p.tokens, p.seed): run_point(p) for p in keep}
    return sorted(runs.values(), key=lambda r: (r["parameters"], r["tokens_seen"], r["point"]["seed"]))

def _cli() -> None:
    parser = argparse.ArgumentParser(prog="python -m lab.scaling")
    parser.add_argument("--grid", choices=sorted(GRIDS))
    parser.add_argument("--list", action="store_true", help="print the cached results; run nothing")
    parser.add_argument("--point", help="internal: train this point (JSON) and write --out")
    parser.add_argument("--change", help="internal: with --point, train it with this change to the model (JSON)")
    parser.add_argument("--data", help="internal: with --point, train it on this recipe's data (JSON)")
    parser.add_argument("--behaviour", action="store_true", help="internal: with --point, also measure behaviour")
    parser.add_argument("--width", choices=("sp", "mup"), help="internal: with --point, train in this parametrisation")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.point:
        fields = json.loads(args.point)
        point = GridPoint(**{**fields, "evals": tuple(fields.get("evals", ()))})
        result = (train_change(point, json.loads(args.change)) if args.change else
                  train_data(point, json.loads(args.data)) if args.data else
                  train_behaviour(point) if args.behaviour else
                  train_width(point, args.width == "mup") if args.width else train_point(point))
        atomic_json(result, Path(args.out))
        return
    for point in GRIDS[args.grid]:
        if args.list and not is_cached(point):
            print(f"{point.name} {point.tokens:>9,} seed {point.seed} B {point.batch}: not run")
            continue
        r = run_point(point)
        print(f"{point.name} {point.tokens:>9,} seed {point.seed} B {point.batch}: held-out {r['held_out']:.4f}"
              f"  {r['seconds']:6.1f} s", flush=True)


if __name__ == "__main__":
    _cli()

