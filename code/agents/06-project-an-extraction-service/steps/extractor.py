"""EXTRACTOR: Book 16's own model, a character-level lab.gpt.GPT trained from scratch to
answer a document followed by a field's name with that field's value. Trained once per
configuration, in a pinned subprocess, and cached: python extractor.py --train STEM."""
import json
import random
import sys
from pathlib import Path

from docs import FIELDS, NEW_FAMILIES, TRAIN_FAMILIES, documents
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

VOCAB = ["<pad>", "\n"] + [chr(c) for c in range(32, 127)]
INDEX = {ch: i for i, ch in enumerate(VOCAB)}
WINDOW, ANSWER = 256, 16  # positions the model has; room kept for an answer
CONFIG = {"d": 96, "heads": 4, "layers": 3, "steps": 5000, "batch": 32, "lr": 2e-3,
          "train_docs": 8000, "new_docs": 0, "seed": 1}


def encode(text):
    return [INDEX[ch] for ch in text]


def prompt(doc, field):
    return f"{doc}\n{field}:"


def fits(doc):
    return len(prompt(doc, "destination")) + ANSWER <= WINDOW


def train_set(config):
    docs = documents(config["train_docs"], TRAIN_FAMILIES, "train")
    docs += documents(config["new_docs"], NEW_FAMILIES, "train-new")  # none at first
    return [d for d in docs if fits(d[0])]


def stem(config):
    here = Path(__file__).resolve().parent
    code = [(here / f).read_text(encoding="utf8") for f in ("extractor.py", "docs.py")]
    return "agents-extractor-" + fingerprint(json.dumps(config, sort_keys=True), code)


def _train(name):
    import time

    import torch
    from lab.gpt import GPT, GPTConfig

    config = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    torch.manual_seed(config["seed"])
    rng, docs = random.Random(config["seed"]), train_set(config)
    model = GPT(GPTConfig(len(VOCAB), config["d"], config["heads"], config["layers"], WINDOW))
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)
    losses, begin, steps = [], time.perf_counter(), config["steps"]
    for step in range(steps):  # warm up over 100 steps, then decay linearly to a tenth
        scale = min((step + 1) / 100, 1 - 0.9 * step / steps)
        for group in opt.param_groups:
            group["lr"] = config["lr"] * scale
        xs, ys = [], []
        for doc, record, _ in rng.choices(docs, k=config["batch"]):
            field = rng.choice(FIELDS)
            p, a = encode(prompt(doc, field)), encode(f"{record[field]}\n")
            xs.append(p + a[:-1])
            ys.append([-100] * (len(p) - 1) + a)
        width = max(map(len, xs))
        x = torch.tensor([s + [0] * (width - len(s)) for s in xs])
        y = torch.tensor([s + [-100] * (width - len(s)) for s in ys])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                                 ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    every = steps // 25
    curve = [round(sum(losses[i:i + every]) / every, 4) for i in range(0, steps, every)]
    report = {**config, "documents": len(docs), "seconds": round(time.perf_counter() - begin),
              "curve": curve, "torch": torch.__version__}
    atomic_save(model.state_dict(), cache_dir() / f"{name}.pt")
    atomic_json(report, cache_dir() / f"{name}.json")


def load(**changes):
    """(model, report): EXTRACTOR with CONFIG and any changes, trained once and cached."""
    import torch
    from lab.gpt import GPT, GPTConfig

    config = {**CONFIG, **changes}
    name = stem(config)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(config, cache_dir() / f"{name}.spec.json")
    cached_run(name, [sys.executable, str(Path(__file__).resolve()), "--train", name])
    model = GPT(GPTConfig(len(VOCAB), config["d"], config["heads"], config["layers"], WINDOW))
    model.load_state_dict(torch.load(cache_dir() / f"{name}.pt", weights_only=True))
    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return model.eval(), {**report, "stem": name}


def extract(model, docs, fields=FIELDS, temperature=0.0, seed=0):
    """For each document, {field: (value, log-probability of the value and its end)}, greedy
    at temperature 0. Prompts of one length share a batch; a prompt longer than the window
    goes in as it is."""
    import torch

    g, groups = torch.Generator().manual_seed(seed), {}
    out = [{} for _ in docs]
    for i, d in enumerate(docs):
        for f in fields:
            groups.setdefault(len(prompt(d, f)), []).append((i, f))
    for length in sorted(groups):
        rows = groups[length]
        ids = torch.tensor([encode(prompt(docs[i], f)) for i, f in rows])
        texts, logp = [""] * len(rows), [0.0] * len(rows)
        done = torch.zeros(len(rows), dtype=torch.bool)
        for _ in range(ANSWER):
            with torch.no_grad():
                logits = model(ids)[:, -1].log_softmax(-1)
            draw = torch.multinomial((logits / max(temperature, 1e-6)).softmax(-1), 1,
                                     generator=g)[:, 0] if temperature else logits.argmax(-1)
            for k, t in enumerate(draw.tolist()):
                if not done[k]:
                    texts[k] += VOCAB[t]
                    logp[k] += logits[k, t].item()
            done |= draw == INDEX["\n"]
            ids = torch.cat([ids, draw[:, None]], 1)
            if done.all():
                break
        for k, (i, f) in enumerate(rows):
            out[i][f] = (texts[k].rstrip("\n"), round(logp[k], 4))
    return out


def as_record(answers):
    """A document's answers as a record: the values, with numbers as integers."""
    record = {f: v for f, (v, _) in answers.items()}
    for f in ("weight", "pieces"):
        if f in record and record[f].isdigit():
            record[f] = int(record[f])
    return record


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    _train(sys.argv[2])
