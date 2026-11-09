"""Planning a run before running it (Book 6 ch. 24): a sheet of line items, a finish-time distribution, and a gate.

plan() writes a Plan from counted quantities (lab/accounting.py) and one measured rate: the run's parameters, tokens,
updates, memory per machine and checkpoint bytes, and its wall time as line items, each an estimate a run can score.
finish_time() draws the wall time of many runs of a plan whose machines fail: failures arrive at random, as an
exponential distribution, and each one costs the work since the last checkpoint and a restart. go_no_go() reads a
rehearsal's run directory and lists every check it cannot pass; an empty list is a go.
"""
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lab.accounting import memory_bytes, parameters
from lab.gpt import GPTConfig


@dataclass
class Plan:
    parameters: int
    tokens: int
    updates: int
    memory: dict  # bytes per machine, by component, from accounting.memory_bytes
    checkpoint_bytes: int  # parameters and optimiser state
    lines: dict = field(default_factory=dict)  # seconds of wall time, by line item
    machines: int = 1
    mtbf_hours: float | None = None  # mean time between failures of one machine
    interval: float = math.inf  # seconds of work between checkpoints
    ckpt_seconds: float = 0.0
    restart_seconds: float = 0.0
    rate_sd: float = 0.0  # the spread of the rate from run to run, as a share

    @property
    def seconds(self) -> float:
        return sum(self.lines.values())

    def table(self) -> str:
        rows = [f"{'line':16s}{'seconds':>12s}{'share':>8s}"]
        rows += [f"{k:16s}{v:12,.1f}{v / self.seconds:8.1%}" for k, v in self.lines.items()]
        return "\n".join([*rows, f"{'total':16s}{self.seconds:12,.1f}"])


def plan(cfg, tokens, tokens_per_second, *, machines=1, mtbf_hours=None, ckpt_seconds=0.0, eval_fraction=0.0,
         restart_seconds=0.0, interval=None, fixed=None, optimiser="adamw", dtype_bytes=4, rate_sd=0.0) -> Plan:
    """The sheet of a run of cfg (d, heads, blocks, block_size, batch, and checkpoint_every in updates) on `tokens`
    tokens at a measured `tokens_per_second` for all machines together. Lines: the updates; evaluation, a share of
    them; one save every checkpoint_every updates, or every `interval` seconds of work if given; the fixed lines
    given, such as start-up; and the expected time lost to failures, each costing half a segment of work and a
    restart, at machines / mtbf_hours failures an hour of wall time. Memory is per machine, the batch split evenly."""
    shape = GPTConfig(getattr(cfg, "vocab_size", 528), cfg.d, cfg.heads, cfg.blocks, cfg.block_size,
                      getattr(cfg, "ff_mult", 4))
    P, updates = parameters(shape)["total"], math.ceil(tokens / (cfg.batch * cfg.block_size))
    memory = memory_bytes(shape, max(1, cfg.batch // machines), cfg.block_size, dtype_bytes, optimiser)
    work = tokens / tokens_per_second
    every = getattr(cfg, "checkpoint_every", None)
    saves = int(work // interval) if interval else updates // every if every else 0
    lines = {"updates": work, "evaluation": eval_fraction * work, "checkpoints": saves * ckpt_seconds,
             **(fixed or {})}
    interval = work / saves if saves else math.inf
    if mtbf_hours:
        rate = machines / (mtbf_hours * 3600)  # failures a second of wall time
        lost = (min(interval, work) + ckpt_seconds) / 2 + restart_seconds  # expected cost of one failure
        base = sum(lines.values())
        lines["failures"] = base / (1 - rate * lost) - base if rate * lost < 1 else math.inf
    return Plan(P, tokens, updates, memory, (1 + (2 if optimiser == "adamw" else 0)) * P * dtype_bytes, lines,
                machines, mtbf_hours, interval, ckpt_seconds, restart_seconds, rate_sd)


def finish_time(plan: Plan, n=10000, seed=0) -> np.ndarray:
    """Wall seconds of n runs of the plan. Each run's work is the plan's lines without "failures", scaled by a rate
    drawn with spread rate_sd; it proceeds in segments of `interval` seconds of work and one save; a failure loses
    the segment under way and costs a restart, and the run resumes from its last save."""
    rng = np.random.default_rng(seed)
    base = sum(v for k, v in plan.lines.items() if k != "failures")
    work = base * np.exp(rng.normal(0.0, plan.rate_sd, n)) if plan.rate_sd else np.full(n, base)
    if not plan.mtbf_hours:
        return work
    segment = min(plan.interval, base) + plan.ckpt_seconds  # wall seconds of one segment, save included
    rate = plan.machines / (plan.mtbf_hours * 3600)
    left, wall = work.copy(), np.zeros(n)
    while (on := left > 0).any():
        t = rng.exponential(1 / rate, n)  # wall seconds to the next failure
        ends = on & (t >= left)
        wall[ends] += left[ends]
        left[ends] = 0
        hit = on & ~ends
        kept = np.floor(t[hit] / segment) * segment  # whole segments saved before the failure
        wall[hit] += t[hit] + plan.restart_seconds
        left[hit] -= kept
    return wall


def save_plan(p: Plan, path) -> None:
    Path(path).write_text(json.dumps(asdict(p), indent=1), encoding="utf8")


def go_no_go(run_dir) -> list[str]:
    """Every check a rehearsal's run directory fails; an empty list is a go. The rehearsal must have: a plan.json, a
    manifest whose code, data and tokeniser are those here now, a log line for every update, a resume at the last
    checkpoint before each kill in kills.json, a held-out loss half a nat below the untrained model, a card from its
    own files and a rate within 25 % of the plan's."""
    from lab.run import RunConfig, manifest, model_card  # imported here: the planner itself needs no PyTorch run

    run, problems = Path(run_dir), []

    def read(name):
        return json.loads((run / name).read_text(encoding="utf8"))

    def check(name, test):
        try:
            problem = test()
        except FileNotFoundError as error:
            problem = f"no {Path(error.filename).name}"
        if problem:
            problems.append(f"{name}: {problem}")

    def frozen():
        saved = read("manifest.json")
        now = manifest(RunConfig(**saved["config"]))
        return ", ".join(f"the {k} changed" for k in ("code", "data", "tokenizer") if saved[k] != now[k])

    def logged():
        steps = [json.loads(x)["step"] for x in (run / "log.jsonl").read_text(encoding="utf8").splitlines()]
        n = read("manifest.json")["config"]["steps"]
        return "" if steps == list(range(n)) else f"{len(steps)} lines for {n} updates"

    def resumed():
        every, kills = read("manifest.json")["config"]["checkpoint_every"], read("kills.json")
        if not kills:
            return "no kill was staged"
        want, got = [k // every * every for k in kills], read("result.json")["resumed_at"]
        return "" if got == want and all(want) else f"resumed at {got}, each kill's last checkpoint is at {want}"

    def learned():
        return "" if read("result.json")["held_out"] < math.log(528) - 0.5 else "the loss did not fall by half a nat"

    def carded():
        return "" if (run / "card.md").read_text(encoding="utf8") == model_card(run) else "the card is not the run's"

    def on_rate():
        p, r = read("plan.json"), read("result.json")
        planned = p["lines"]["updates"] * r["updates"] / p["updates"]
        return "" if abs(r["seconds"] / planned - 1) <= 0.25 else f"{r['seconds'] / planned:.2f} times the plan"

    for name, test in (("plan", lambda: "" if read("plan.json") else "empty"), ("frozen", frozen), ("log", logged),
                       ("restart", resumed), ("loss", learned), ("card", carded), ("rate", on_rate)):
        check(name, test)
    return problems
