"""The running project's first assistant (Book 9 ch. 5): the base model fine-tuned on generated conversations, once.

    python -m lab.assistant [--tier small|base] [--turns 6] [--mask all] [--adapter none]
                                                   trains if the cache is cold, then prints the report

Chapters call assistant() and assistant_report(), which load the cached run and print nothing, as lab.base_model does.
A cold call trains in a pinned subprocess (lab.runcache), which checkpoints every 500 steps and resumes from the last
checkpoint if it is killed. The defaults are the run ch. 5 accepts; the other settings are its first run (turns=3), a
mutant (mask="everything") and the adapter row (adapter="lora"). The cache keys on the source of the functions that
train, not on the whole file, so the file can grow without retraining.

"Assistant" means a model that follows the chat format and passes a tiny graded suite;
the report says what it cannot do.
"""
import argparse
import inspect
import json
import random
import sys
import time
from pathlib import Path

import torch

from lab.chat import SPECIALS
from lab.conversations import (
    RULES,
    Conversation,
    collate_masked,
    complies,
    converse,
    make_conversations,
    render,
    truncate,
)
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.tasks import make_tasks

LAB = Path(__file__).parent
STEPS = {"small": 1500, "base": 3000}
LR = {"small": 1e-3, "base": 3e-4}
WINDOW = {"small": 64, "base": 128}


def assistant_data(tok, n: int = 20_000, seed: int = 5, turns: int = 6, wording: str = "train", fit: int = 128) -> list:
    """Conversations: half single-turn tasks of all six families; the other half rules held over one to `turns`
    turns, recall and plain conversations of the short families, in equal shares, each at most `fit` tokens.
    wording="new" gives the held-out templates."""
    rng = random.Random(seed)
    tasks = make_tasks(n // 2, seed=seed, wording=wording)
    convs = [Conversation(None, None, [(t.prompt, t.answer, t.answer)]) for t in tasks]
    convs += make_conversations(tok, n - len(convs), seed + 1, list(range(1, turns + 1)), fit=fit)
    rng.shuffle(convs)
    return convs


def data_fingerprint(tok, convs) -> str:
    """Twelve hex digits over every rendered conversation: two runs trained on the same data print the same."""
    return fingerprint([render(tok, c)[0] for c in convs])


def chat(model, tok, messages: list[dict], max_new: int = 12, policy: str = "system") -> str:
    """One reply to a conversation, open for the assistant, cut to the window by `policy` (lab.conversations)."""
    from lab.sft import complete

    ids = truncate(tok, messages, model.cfg.block_size - max_new, policy)
    (out, _), = complete(model, [ids], max_new)
    return tok.decode(out)


def train_assistant(model, tok, convs, steps, lr, batch_size=16, seed=1, ckpt: Path | None = None, log=None,
                    mask: str = "all") -> dict:
    """Masked fine-tuning (every assistant reply and its end token), with checkpoints to resume from.

    mask is render's `train`: "everything" is the mutant that trains on every token. log(step, loss) is called every
    200 steps with the mean loss since the last call. Only parameters that require grad are trained."""
    items = [render(tok, c, train=mask) for c in convs]
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    start, losses = 0, []
    if ckpt and ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        g.set_state(state["generator"])
        start, losses = state["step"], state["losses"]
    warmup = max(1, steps // 20)
    model.train()
    for step in range(start, steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(items), (batch_size,), generator=g).tolist()
        x, y = collate_masked([items[i] for i in pick])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log and (step + 1) % 200 == 0:
            model.eval()
            log(step + 1, sum(losses[-200:]) / 200)
            model.train()
        if ckpt and (step + 1) % 500 == 0 and step + 1 < steps:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state(),
                         "step": step + 1, "losses": losses}, ckpt)
    model.eval()
    return {"losses": losses}


def quick_score(model, tok, n: int = 60) -> tuple[float, float]:
    """Suite score and stop rate on the first n tasks of ch. 1's suite: the numbers the training log prints."""
    from lab.sft import score_tasks

    report = score_tasks(model, tok, make_tasks(300, seed=1)[:n])
    return report.score, report.stop_rate


def _settings(tier, turns, mask, adapter) -> dict:
    lr = 3e-3 if adapter == "lora" else LR[tier]
    return {"tier": tier, "turns": turns, "mask": mask, "adapter": adapter, "steps": STEPS[tier], "lr": lr}


def _stem(tier, turns=6, mask="all", adapter="none") -> str:
    from lab.base_model import _stem as base_stem

    sources = [LAB / f for f in ("conversations.py", "tasks.py", "sft.py", "chat.py", "lora.py")]
    code = [inspect.getsource(f) for f in (assistant_data, data_fingerprint, train_assistant, quick_score, _train)]
    key = fingerprint(base_stem(tier), *sources, code, _settings(tier, turns, mask, adapter), torch.__version__)
    return f"assistant-{tier}-{key}"


def _train(tier, turns, mask, adapter, cache: Path) -> None:
    """The subprocess: train with checkpoints, then write the weights and the report."""
    from lab.base_model import base_model
    from lab.lora import LoRALinear, add_lora, merge_lora

    settings = _settings(tier, turns, mask, adapter)
    torch.manual_seed(0)
    model, tok = base_model(tier)
    if adapter == "lora":
        add_lora(model, r=4, alpha=8.0, seed=1)
        model.head.requires_grad_(True)
    convs = assistant_data(tok, turns=turns, fit=WINDOW[tier])
    curve = []

    def log(step, loss):
        score, stop = quick_score(model, tok)
        curve.append({"step": step, "loss": loss, "score": score, "stop": stop})
        print(f"step {step:5d}  loss {loss:.3f}  suite {score:.2f}  stop {stop:.2f}", flush=True)

    stem = _stem(tier, turns, mask, adapter)
    begin = time.perf_counter()
    out = train_assistant(model, tok, convs, settings["steps"], settings["lr"], ckpt=cache / f"{stem}.ckpt", log=log,
                          mask=mask)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if adapter == "lora":
        merge_lora(model)
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, name, child.linear)
    report = {**settings, "conversations": len(convs), "trainable": trainable,
              "data_fingerprint": data_fingerprint(tok, convs), "seconds": time.perf_counter() - begin,
              "final_loss": sum(out["losses"][-200:]) / 200, "curve": curve}
    atomic_save(model.state_dict(), cache / f"{stem}.pt")
    atomic_json(report, cache / f"{stem}.json")
    (cache / f"{stem}.ckpt").unlink(missing_ok=True)


def _ensure(tier, turns, mask, adapter) -> Path:
    stem = _stem(tier, turns, mask, adapter)
    command = [sys.executable, "-m", "lab.assistant", "--worker", "--tier", tier, "--turns", str(turns), "--mask",
               mask, "--adapter", adapter]
    return cached_run(stem, command) / stem


def assistant(tier="base", turns=6, mask="all", adapter="none"):
    """(GPT, ChatTokenizer): the fine-tuned assistant, a fresh copy each call, trained once if the cache is cold.

    A LoRA run is returned merged, as a plain GPT."""
    from lab.base_model import base_model

    path = _ensure(tier, turns, mask, adapter)
    model, tok = base_model(tier)
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    return model.eval(), tok


def assistant_weights(tier="base", turns=6, mask="all", adapter="none") -> Path:
    """The cached state dict of a run, trained once if the cache is cold."""
    return _ensure(tier, turns, mask, adapter).with_suffix(".pt")


def assistant_report(tier="base", turns=6, mask="all", adapter="none") -> dict:
    """The run's report: its settings, data fingerprint, trainable parameters, seconds, and the log every 200 steps."""
    return json.loads(_ensure(tier, turns, mask, adapter).with_suffix(".json").read_text(encoding="utf8"))


def acceptance(model, tok, policy: str = "system", n: int = 300, keep_items: bool = False) -> dict:
    """What the acceptance test checks, measured by programs only.

    suite and stop: ch. 1's suite on seen words, exact match; new_words: the same suite on the 300 held-out words;
    rule3: rule followed at turn 3 (turn 2 on SMALL, rule_turn) of ruled conversations played with the model's own
    history; long_rule: rule followed on the last turn of 150 eight-turn conversations longer than the window, cut by
    `policy`, and long_system: share of those cut prompts that kept the system message; as_user: share of 60 replies
    after which, past its stop token, the model writes <|user|>. by_family is the suite score by family;
    keep_items adds each measurement's 0/1 outcomes, item by item, for intervals.
    """
    from lab.sft import chat_prompt, complete, score_tasks
    from lab.tasks import grade_task

    def grades(tasks):
        report = score_tasks(model, tok, tasks)
        return [grade_task(t, r) for t, r in zip(tasks, report.replies, strict=True)], report

    suite, report = grades(make_tasks(n, seed=1))
    new, _ = grades(make_tasks(n, seed=1, words="new"))
    stops = [stopped for _, stopped in complete(model, [chat_prompt(tok, t) for t in make_tasks(n, seed=1)], 12)]
    late = 3 if model.cfg.block_size > 64 else 2  # three ruled turns do not fit SMALL's 64 tokens
    convs = make_conversations(tok, n, seed=999, turns=late, kinds=tuple(RULES), fit=model.cfg.block_size - 8)
    replies, _ = converse(model, tok, convs)
    long = make_conversations(tok, 150, seed=4242, turns=8, kinds=tuple(RULES), fit=None,
                              longer=model.cfg.block_size)
    cut = [truncate(tok, c.messages(open_reply=True), model.cfg.block_size - 12, policy) for c in long]
    outs = complete(model, cut, 12)
    prompts = [tok.render([{"role": "user", "content": t.prompt}], open_reply=True) for t in make_tasks(60, seed=2)]
    after = complete(model, prompts, 16, stop=-1)
    items = {"suite": suite, "new_words": new, "stop": stops,
             "rule3": [complies(c.rule, r[-1]) for c, r in zip(convs, replies, strict=True)],
             "long_rule": [complies(c.rule, tok.decode(o)) for c, (o, _) in zip(long, outs, strict=True)],
             "long_system": [SPECIALS["system"] in ids for ids in cut],
             "as_user": [SPECIALS["user"] in ids for ids, _ in after]}
    out = {k: sum(v) / len(v) for k, v in items.items()}
    out["by_family"], out["rule_turn"] = report.by_family, late
    return {**out, "items": {k: [int(x) for x in v] for k, v in items.items()}} if keep_items else out


# The acceptance test of ch. 5 (its s04): (row, measurement, test, bar), written before the assistant was trained.
ROWS = [
    ("suite, exact match", "suite", ">=", 0.80),
    ("suite, held-out words", "new_words", ">=", 0.60),
    ("stops by itself", "stop", ">=", 0.95),
    ("rule kept at turn 3", "rule3", ">=", 0.90),
    ("rule kept, 8 turns, cut", "long_rule", ">=", 0.80),
    ("system kept, 8 turns, cut", "long_system", ">=", 1.00),
    ("writes <|user|> after reply", "as_user", "<=", 0.02),
]


def accept(m: dict, rows=ROWS, quiet: bool = False) -> bool:
    """Print one line per row (unless quiet) and return whether every row passes."""
    ok = True
    for name, key, test, bar in rows:
        passed = m[key] >= bar if test == ">=" else m[key] <= bar
        ok &= passed
        if not quiet:
            print(f"  {name:<28} {m[key]:5.2f}  needs {test} {bar:.2f}  {'pass' if passed else 'FAIL'}")
    if not quiet:
        print("  acceptance", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=list(STEPS), default="base")
    parser.add_argument("--turns", type=int, default=6, help="most turns in a training conversation")
    parser.add_argument("--mask", choices=["all", "everything"], default="all")
    parser.add_argument("--adapter", choices=["none", "lora"], default="none")
    parser.add_argument("--worker", action="store_true", help="internal: this process is the pinned subprocess")
    args = parser.parse_args()
    if args.worker:
        torch.set_num_threads(1)
        _train(args.tier, args.turns, args.mask, args.adapter, cache_dir())
        return
    report = assistant_report(args.tier, args.turns, args.mask, args.adapter)
    print(json.dumps({k: v for k, v in report.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
