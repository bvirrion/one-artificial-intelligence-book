"""A training run's log, what is read from it (Book 6 ch. 14), the alarms raised from it (ch. 15), and the evaluation
written into it (ch. 16); a resumed run keeps its log (ch. 17).

RunLog writes one line of JSON per call: the step and its metrics as plain numbers, never tensors. read_log reads it
back as one array per metric, NaN where a line lacks the metric, so metrics logged at different rates share one
index. ema smooths a series without pulling its start to zero. HookStats records the mean, the standard deviation and
the largest absolute value of chosen modules' outputs, only while it is switched on. band gives the lowest, median
and highest value of a metric across runs at each step, and excursion measures how far a run leaves a band, in band
widths. write_csv writes chart data. Watch raises alarms on each update's metrics. EvalHook scores the model on fixed
held-out windows at a chosen cadence. Books 8, 9 and 11 call these.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.trainer import windows


class RunLog:
    """A run's log: one line of JSON per call to log(). Use it as a context manager, or call close()."""

    def __init__(self, path, keep_below: int | None = None):
        """A new log at path; or, with keep_below, the existing log's lines whose step is below it, then the new ones:
        the log of a run resumed at update keep_below, without the lines of the updates it will do again (ch. 17)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if keep_below is not None and self.path.exists():
            kept = [line for line in self.path.read_text(encoding="utf8").splitlines(keepends=True)
                    if line.endswith("\n") and json.loads(line)["step"] < keep_below]  # a line cut by a kill has no end
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text("".join(kept), encoding="utf8")
            os.replace(tmp, self.path)
            self.file = self.path.open("a", encoding="utf8")
        else:
            self.file = self.path.open("w", encoding="utf8")

    def log(self, step: int, **metrics) -> None:
        """Write the step and its metrics. Each metric must be a plain number: call .item() on a tensor first."""
        for name, value in metrics.items():
            if not isinstance(value, int | float):
                raise TypeError(f"metric {name} is a {type(value).__name__}, not a number: log value.item()")
        self.file.write(json.dumps({"step": step, **metrics}) + "\n")

    def flush(self) -> None:
        """Push every line written so far to the operating system: a process killed after this loses none of them."""
        self.file.flush()

    def close(self) -> None:
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_log(path) -> dict[str, np.ndarray]:
    """The log as one array per metric, NaN on the lines that lack it."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: np.array([row.get(k, np.nan) for row in rows], dtype=float) for k in keys}


def ema(x, beta: float) -> np.ndarray:
    """The exponential moving average of x, divided by 1 - beta^(t+1) so that its first values are not pulled to 0."""
    out, m = np.empty(len(x)), 0.0
    for t, v in enumerate(x):
        m = beta * m + (1 - beta) * v
        out[t] = m / (1 - beta ** (t + 1))
    return out


class HookStats:
    """Forward hooks on named modules, by default every block of a lab GPT. While on is true, each records the mean,
    the standard deviation and the largest absolute value of its module's output; pop() returns what was recorded
    and empties it. Switch it off before an evaluation, whose forward passes are not the update's."""

    def __init__(self, model, modules: dict | None = None):
        modules = modules if modules is not None else {f"block{i}": b for i, b in enumerate(model.blocks)}
        self.on, self.stats = False, {}
        self.handles = [m.register_forward_hook(self._hook(name)) for name, m in modules.items()]

    def _hook(self, name):
        def record(module, inputs, output):
            if self.on:
                x = output.detach()
                self.stats |= {f"{name}_mean": x.mean().item(), f"{name}_std": x.std().item(),
                               f"{name}_max": x.abs().max().item()}
        return record

    def pop(self) -> dict:
        stats, self.stats = self.stats, {}
        return stats

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def band(logs, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Across runs, at each step: the lowest, the median and the highest value of metric."""
    x = np.array([log[metric] for log in logs])
    return x.min(0), np.median(x, 0), x.max(0)


def excursion(x, low, high) -> np.ndarray:
    """How far x lies outside the band [low, high] at each step, in band widths: 0 inside, positive outside."""
    x, low, high = (np.asarray(v, dtype=float) for v in (x, low, high))
    width = np.maximum(high - low, 1e-12)
    return np.maximum(np.maximum(x - high, low - x), 0.0) / width


def write_csv(path, **columns) -> None:
    """Chart data: one column per keyword, all of one length, written with a header line."""
    lengths = {len(v) for v in columns.values()}
    if len(lengths) != 1:
        raise ValueError(f"columns of different lengths: {sorted(lengths)}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = zip(*columns.values(), strict=True)
    Path(path).write_text(",".join(columns) + "\n" + "".join(",".join(f"{v:.6g}" for v in row) + "\n"
                                                             for row in rows), encoding="utf8")


class Watch:
    """Alarms on a run's metrics as it trains (Book 6 ch. 15), from the shapes of ch. 14's healthy runs. Call
    check(step, **metrics) once per update with the logged numbers; it returns the alarms that update raises, as
    short strings, and keeps what it needs of the past. The rules, each skipped while its metric is absent:

    - "<metric> not finite": any metric that is NaN or infinite;
    - "update skipped": the counter `skipped` went up;
    - "loss spike": after warmup, the loss is more than `spike` robust deviations above the median of the last
      `window` updates (the robust deviation is 1.4826 times the median absolute deviation);
    - "norm spike": after warmup, the norm is more than `jump` times the median of the last `window` updates;
    - "update stalled": after warmup, the update ratio over the rate is under `stall` times its median over the
      updates since warmup, or the update ratio is 0;
    - "held-out rising": the held-out loss is above its best so far by more than `rise`.
    """

    def __init__(self, warmup=100, window=100, spike=6.0, jump=3.0, stall=0.2, rise=0.05):
        self.warmup, self.window, self.spike, self.jump = warmup, window, spike, jump
        self.stall, self.rise = stall, rise
        self.loss, self.norm, self.per_lr, self.best, self.skipped = [], [], [], np.inf, 0

    def check(self, step: int, **m) -> list[str]:
        alarms = [f"{k} not finite" for k, v in m.items() if not np.isfinite(v)]
        if m.get("skipped", 0) > self.skipped:
            alarms.append("update skipped")
            self.skipped = m["skipped"]
        late = step >= self.warmup
        if "loss" in m and np.isfinite(m["loss"]):
            recent = np.array(self.loss[-self.window:])
            if late and len(recent):
                mad = 1.4826 * np.median(np.abs(recent - np.median(recent)))
                if m["loss"] > np.median(recent) + self.spike * max(mad, 1e-6):
                    alarms.append("loss spike")
            self.loss.append(m["loss"])
        if "norm" in m and np.isfinite(m["norm"]):
            if late and self.norm and m["norm"] > self.jump * np.median(self.norm[-self.window:]):
                alarms.append("norm spike")
            self.norm.append(m["norm"])
        if "ratio" in m and "lr" in m and np.isfinite(m["ratio"]):
            per_lr = m["ratio"] / m["lr"] if m["lr"] > 0 else 0.0
            if late and (m["ratio"] == 0 or (self.per_lr and per_lr < self.stall * np.median(self.per_lr))):
                alarms.append("update stalled")
            if late:
                self.per_lr.append(per_lr)
        if "val" in m and np.isfinite(m["val"]):
            if m["val"] > self.best + self.rise:
                alarms.append("held-out rising")
            self.best = min(self.best, m["val"])
        return alarms


class EvalHook:
    """The held-out loss on fixed windows every `every` updates (Book 6 ch. 16). Call hook(step, model) after each
    update: it returns {"val": loss} on the updates whose number, counted from 1, is a multiple of every, and {}
    otherwise. The windows are drawn once, at construction, from a generator of the hook's own, so an evaluation draws
    nothing from the run's generators and its cadence cannot change the weights. The model is scored in eval mode
    and left in the mode it was in."""

    def __init__(self, data, n_windows: int = 64, every: int = 100, seed: int = 0, block_size: int = 64):
        g = torch.Generator().manual_seed(seed)
        starts = torch.randint(len(data) - block_size - 1, (n_windows,), generator=g)
        self.x, self.y = windows(data, starts, block_size)
        self.every = every

    @torch.no_grad()
    def __call__(self, step: int, model) -> dict:
        if (step + 1) % self.every:
            return {}
        training = model.training
        model.eval()
        loss = F.cross_entropy(model(self.x).flatten(0, 1), self.y.flatten()).item()
        model.train(training)
        return {"val": loss}
