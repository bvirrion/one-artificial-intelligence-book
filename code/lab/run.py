"""The training run of Book 6, Part II, built a chapter at a time: initialisation and weight decay (ch. 10), paired
comparisons (ch. 11), the update (ch. 12), and the whole run with its manifest, run directory and model card (ch. 17).

    python -m lab.run OUT_DIR [--steps N] [--kill-after N]    run the book's run in OUT_DIR, or resume it there
    python -m lab.run OUT_DIR --manifest PATH                 rerun the run that PATH describes, in OUT_DIR

Frozen with the Part's project (ch. 17). Book 8 ch. 26 and Book 9 call pretrain(); lab.base_model stays as it is.
"""
import argparse
import functools
import json
import os
import platform
import signal
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab import checkpoint
from lab.base_model import domain_losses, full_loss
from lab.chat import MERGES
from lab.corpus import DATA, batch, load_corpus
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.runcache import PINNED, atomic_json, fingerprint
from lab.runlog import EvalHook, RunLog, read_log
from lab.schedules import warmup_cosine


def residual_scale_(model) -> None:
    """Scale the last linear map of every residual branch of a lab GPT by 1/sqrt(2N), in place: each of the 2N
    branches then adds 1/(2N) of the variance it added before, so the stream's variance stays bounded with depth."""
    factor = (2 * len(model.blocks)) ** -0.5
    with torch.no_grad():
        for block in model.blocks:
            block.attention.out.weight.mul_(factor)
            last = block.feed_forward[2] if isinstance(block.feed_forward, nn.Sequential) else block.feed_forward.down
            last.weight.mul_(factor)


def param_groups(model, weight_decay: float) -> list[dict]:
    """AdamW's two groups, decided by the type of the module that owns each parameter, never by its name: the
    weights of linear maps decay; biases, norm gains and embedding tables do not. A tensor shared by two modules,
    such as a tied head and token table, is placed once, by the first module that owns it."""
    decay, keep, seen = [], [], set()
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            linear_weight = isinstance(module, nn.Linear) and name == "weight"
            (decay if linear_weight else keep).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": keep, "weight_decay": 0.0}]


T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23)  # Student's t, two-sided 95 %, 1 to 10 df


def compare_runs(run_fn, a, b, seeds) -> dict:
    """A paired comparison (ch. 11): run_fn(arm, seed) -> held-out loss, for arms a and b on the same seeds, so
    that each seed's two runs share their initial weights and their data order. The mean of the paired differences
    b - a, its standard error and 95 % interval, and a verdict: "b better", "a better", "undetectable" when the
    interval holds 0, or "diverged" when a run's loss is not finite. Past 10 degrees of freedom t is taken as 2.23,
    which widens the interval a little."""
    if len(seeds) < 2:
        raise ValueError("a paired comparison needs at least two seeds")
    la, lb = [run_fn(a, s) for s in seeds], [run_fn(b, s) for s in seeds]
    d = [y - x for x, y in zip(la, lb, strict=True)]
    n = len(d)
    mean = sum(d) / n
    se = (sum((x - mean) ** 2 for x in d) / (n - 1) / n) ** 0.5
    half = T95[min(n - 1, 10) - 1] * se
    if not all(torch.isfinite(torch.tensor(la + lb))):
        verdict = "diverged"
    else:
        verdict = "b better" if mean + half < 0 else "a better" if mean - half > 0 else "undetectable"
    return {"a": la, "b": lb, "diff": mean, "se": se, "low": mean - half, "high": mean + half, "verdict": verdict}


def step_accumulate(model, batches, opt, clip: float) -> dict:
    """One update from a list of micro-batches (x, y), as Book 6 ch. 12 builds it. Each micro-batch's mean loss is
    weighted by its share of the update's targets, so the gradient is the mean over every target even when the last
    micro-batch is short; the global norm is clipped once, after the last backward; then the optimiser steps.
    Returns the update's mean loss and the global gradient norm before and after the clip."""
    opt.zero_grad(set_to_none=True)
    targets = sum(y.numel() for _, y in batches)
    total = 0.0
    for x, y in batches:
        loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        share = y.numel() / targets
        (loss * share).backward()
        total += loss.item() * share
    before = nn.utils.clip_grad_norm_(model.parameters(), clip).item()
    after = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).norm().item()
    opt.step()
    return {"loss": total, "norm_before": before, "norm_after": after}


CODE = ("gpt.py", "chat.py", "corpus.py", "trainer.py", "schedules.py", "ddp.py", "runcache.py", "base_model.py",
        "checkpoint.py", "runlog.py", "run.py")  # every module of the lab that a run executes
DATA_FILES = {"base": ("one_course_corpus.txt.xz", "one_course_corpus.index.tsv")}


@dataclass(frozen=True)
class RunConfig:
    """Everything a run's weights depend on apart from the code and the machine, which manifest() records. The
    defaults are the book's run: G3 and the book's recipe, 2,000 updates of 16 windows of 64 tokens."""
    corpus: str = "base"
    d: int = 64
    heads: int = 4
    blocks: int = 2
    block_size: int = 64
    batch: int = 16
    steps: int = 2000
    peak: float = 8e-3
    warmup: int = 100
    floor: float = 0.1  # the cosine ends at floor times the peak
    weight_decay: float = 0.1
    clip: float = 1.0
    seed: int = 1
    eval_every: int = 100
    eval_windows: int = 64
    checkpoint_every: int = 500

    def lr(self, step: int) -> float:
        return warmup_cosine(step, self.steps, self.warmup, self.peak, min_lr=self.peak * self.floor)


@dataclass
class RunResult:
    out_dir: str
    digest: str
    held_out: float
    by_domain: dict
    parameters: int
    train_tokens: int
    val_tokens: int
    updates: int
    resumed_at: list
    seconds: float


def manifest(cfg: RunConfig) -> dict:
    """What a rerun needs, and where a rerun's differences are looked for: the configuration and its hash, a hash of
    the lab's code, of the data and of the tokeniser, the versions of Python and the libraries, the thread count, the
    kernels PyTorch chose, and the environment variables that pin them."""
    lab = Path(__file__).parent
    return {"config": asdict(cfg), "config_hash": checkpoint.config_hash(asdict(cfg)),
            "code": fingerprint(*(lab / name for name in CODE)),
            "data": fingerprint(*(DATA / name for name in DATA_FILES[cfg.corpus])), "tokenizer": fingerprint(MERGES),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "threads": torch.get_num_threads(), "kernels": torch.backends.cpu.get_cpu_capability(),
            "env": {name: os.environ.get(name) for name in sorted(PINNED)}}


def manifest_diff(a: dict, b: dict) -> list[str]:
    """Every entry on which two manifests differ, as "key: a -> b", with nested keys joined by a dot."""
    def flat(m, prefix=""):
        out = {}
        for k, v in m.items():
            out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
        return out
    fa, fb = flat(a), flat(b)
    return [f"{k}: {fa.get(k)!r} -> {fb.get(k)!r}" for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)]


@functools.cache
def _corpus(name: str):
    """The tokenised corpus, once per process: a forked child inherits it, and does not tokenise it again."""
    return load_corpus(name)


def _data_generator(cfg: RunConfig) -> torch.Generator:
    """The generator that chooses the batches: the only one the run's data order depends on."""
    return torch.Generator().manual_seed(cfg.seed)


def _resume(state: checkpoint.TrainState, path: Path) -> int:
    """Restore the complete training state from path if it exists; the update to start from."""
    if path.exists():
        checkpoint.load(path, state)
    return state.step


def _flush(log: RunLog) -> None:
    """Before a checkpoint: every line of the updates it holds must be on disk if the process is killed after it."""
    log.flush()


def pretrain(cfg: RunConfig, out_dir, kill_after: int | None = None) -> RunResult:
    """Run cfg in out_dir, or resume it from out_dir's checkpoint. The run directory gets manifest.json at the start;
    log.jsonl, one line per update (loss, lr, the norm before the clip; val on the evaluation's cadence; seconds at
    each checkpoint); checkpoint.pt every checkpoint_every updates and at the end; resumes.json, the update each
    resume started from and how the manifest changed; and at the end result.json and card.md. With kill_after, the
    process sends itself SIGKILL after that update, as a preemption would: the restart test's kill."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    corpus = _corpus(cfg.corpus)
    torch.manual_seed(cfg.seed)
    model = GPT(GPTConfig(corpus.tok.vocab_size, cfg.d, cfg.heads, cfg.blocks, cfg.block_size))
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.peak)
    state = checkpoint.TrainState(model, opt, _data_generator(cfg), 0, asdict(cfg))
    start, now = _resume(state, out / "checkpoint.pt"), manifest(cfg)
    resumes = json.loads((out / "resumes.json").read_text(encoding="utf8")) if (out / "resumes.json").exists() else []
    if start:
        saved = json.loads((out / "manifest.json").read_text(encoding="utf8"))
        resumes.append({"step": start, "differences": manifest_diff(saved, now)})
        atomic_json(resumes, out / "resumes.json")
    else:
        atomic_json(now, out / "manifest.json")
    hook = EvalHook(corpus.val, cfg.eval_windows, cfg.eval_every, block_size=cfg.block_size)
    with RunLog(out / "log.jsonl", keep_below=start) as log:
        kept = read_log(log.path).get("seconds", np.array([0.0]))
        seconds = float(np.nanmax(kept)) if np.isfinite(kept).any() else 0.0  # what the updates kept took
        began = time.perf_counter()
        for step in range(start, cfg.steps):
            lr = cfg.lr(step)
            for group in opt.param_groups:
                group["lr"] = lr
            x, y = batch(corpus.train, cfg.block_size, cfg.batch, state.data)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            metrics = {"loss": loss.item(), "lr": lr, "norm": norm.item(), **hook(step, model)}
            if (step + 1) % cfg.checkpoint_every == 0 or step + 1 == cfg.steps:
                log.log(step, **metrics, seconds=seconds + time.perf_counter() - began)
                _flush(log)
                state.step = step + 1
                checkpoint.save(out / "checkpoint.pt", state)
            else:
                log.log(step, **metrics)
            if step + 1 == kill_after:
                os.kill(os.getpid(), signal.SIGKILL)
    final = read_log(out / "log.jsonl")
    result = RunResult(str(out), digest(model), full_loss(model, corpus.val), domain_losses(model, corpus),
                       sum(p.numel() for p in model.parameters()), len(corpus.train), len(corpus.val), cfg.steps,
                       [r["step"] for r in resumes], float(np.nanmax(final["seconds"])))
    atomic_json(asdict(result), out / "result.json")
    (out / "card.md").write_text(model_card(out), encoding="utf8")
    return result


def killed_run(cfg: RunConfig, out_dir, kills) -> list[int]:
    """Run cfg in out_dir in a child process killed by SIGKILL after each update of kills in turn, then once more to
    the end: the restart test of a whole run. Returns each child's exit status, -9 for a kill. The children are forked,
    so they run this process's code as it stands, with any function of this module replaced."""
    statuses = []
    for kill in [*kills, None]:
        pid = os.fork()
        if pid == 0:
            try:
                pretrain(cfg, out_dir, kill_after=kill)
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        statuses.append(-os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status))
    return statuses


def model_card(run_dir) -> str:
    """A one-page model card in the nine sections of Mitchell et al. (2019), written from the run directory's
    manifest, result and log: no number on it is typed, and a section a run cannot fill says so."""
    run = Path(run_dir)
    m = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    r = json.loads((run / "result.json").read_text(encoding="utf8"))
    log = read_log(run / "log.jsonl")
    c = m["config"]
    tokens = c["steps"] * c["batch"] * c["block_size"]
    evals = ~np.isnan(log["val"])
    resumed = " and ".join(f"{s:,}" for s in r["resumed_at"])
    domains = list(r["by_domain"].items())
    return "\n".join([
        f"MODEL CARD  {run.name}, fingerprint {r['digest']}",
        f"Written by lab.run.model_card from {run.name}/manifest.json, result.json and log.jsonl; no number is typed.",
        "",
        f"Model details     decoder-only transformer, {r['parameters']:,} parameters: d {c['d']}, {c['heads']} heads, "
        f"{c['blocks']} blocks, context {c['block_size']}",
        f"                  {c['steps']:,} updates of {c['batch']} windows, {tokens:,} tokens; AdamW, peak "
        f"{c['peak']:g}, warmup {c['warmup']},",
        f"                  cosine to {c['floor']:g} of the peak, decay {c['weight_decay']:g}, clip {c['clip']:g}, "
        f"seed {c['seed']}",
        f"                  {r['seconds']:.0f} s of updates on {m['threads']} thread(s), "
        f"{m.get('kernels', 'unrecorded')} kernels; "
        f"{f'resumed at update {resumed}' if resumed else 'never resumed'}",
        f"                  code {m['code']}, PyTorch {m['torch']}, Python {m['python']}",
        "Intended use      teaching: to be trained, read and taken apart; nothing a person relies on",
        "Factors           the corpus's subjects, scored apart below; no other factor was evaluated",
        "Metrics           loss in nats per token on held-out text: all of it at the end,",
        "                  a few fixed windows on the way",
        f"Evaluation data   every tenth chapter of each subject, held out whole: {r['val_tokens']:,} tokens",
        f"Training data     the {c['corpus']!r} corpus, chapters of the One Course books: "
        f"{r['train_tokens']:,} tokens, read {tokens / r['train_tokens']:.2f} times;",
        f"                  data {m['data']}, tokeniser {m['tokenizer']}",
        f"Quantitative      held-out loss {r['held_out']:.3f}; on {c['eval_windows']} fixed windows "
        f"{log['val'][evals][-1]:.3f} at update {int(log['step'][evals][-1]) + 1:,}",
        "  analyses        " + ", ".join(f"{k} {v:.3f}" for k, v in domains[:3]),
        "                  " + ", ".join(f"{k} {v:.3f}" for k, v in domains[3:]),
        "Ethical           trained only on the series' own text; not evaluated for safety, bias or accuracy",
        "Caveats           English only; knows the books' subjects and nothing after them; writes their surface,",
        "                  not reliable facts; every number measured on one machine",
    ]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run, resume or rerun the book's run in a run directory.")
    parser.add_argument("out_dir")
    parser.add_argument("--manifest", help="rerun the run this manifest describes, and print how the machine differs")
    parser.add_argument("--steps", type=int, help="updates, for a short run of the book's recipe")
    parser.add_argument("--kill-after", type=int, help="send this process SIGKILL after that update")
    args = parser.parse_args()
    if args.manifest:
        saved = json.loads(Path(args.manifest).read_text(encoding="utf8"))
        cfg = RunConfig(**saved["config"])
        for line in manifest_diff(saved, manifest(cfg)):
            print(f"differs from the manifest: {line}")
    else:
        cfg = RunConfig() if args.steps is None else RunConfig(steps=args.steps)
    result = pretrain(cfg, args.out_dir, kill_after=args.kill_after)
    print(f"fingerprint {result.digest}; held-out loss {result.held_out:.4f}")


if __name__ == "__main__":
    main()
