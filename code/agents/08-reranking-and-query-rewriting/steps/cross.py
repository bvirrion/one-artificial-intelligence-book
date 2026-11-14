"""CROSS: a reranker that reads the question and a paragraph together. Book 5's BASE, with a
linear head on its last position, fine-tuned to pick the paragraph that followed a sentence
among four of the same document or another. Trained once on the paragraphs of the documents
BASE trained on, in a pinned subprocess, and cached: python cross.py --train STEM."""
import json
import random
import sys
from pathlib import Path

from lab.rag import SENTENCE
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint

CONFIG = {"steps": 2000, "groups": 8, "size": 4, "lr": 3e-4, "seed": 0}
QUESTION, WINDOW = 56, 128  # tokens kept of the question, and in all


def pairs(documents):
    """(question, rest of the paragraph, the document's paragraphs), each prose paragraph."""
    out = []
    for _, _, text in documents:
        paras = [p for p in text.split("\n\n") if len(p) > 200]
        for p in paras:
            parts = SENTENCE.split(p)
            if 300 < len(p) < 1500 and len(parts) >= 3 and 40 < len(parts[0]) < 250:
                out.append((parts[0], p[len(parts[0]):].strip(), paras))
    return out


def sequence(tok, question, paragraph):
    ids = tok.encode(question)[-QUESTION:] + tok.encode("\n") + tok.encode(paragraph[:300])
    return ids[:WINDOW]


def batch(tok, data, rng, config):
    import torch

    seqs = []
    for _ in range(config["groups"]):  # the right paragraph first, then three others
        question, right, paras = rng.choice(data)
        others = [p for p in paras if not p.endswith(right)]
        for k in range(config["size"]):
            if k == 0:
                text = right
            elif others and rng.random() < 2 / 3:
                text = rng.choice(others)  # same document: the hard case
            else:
                text = rng.choice(rng.choice(data)[2])
            seqs.append(sequence(tok, question, text))
    x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x, torch.tensor([len(s) - 1 for s in seqs])


def stem(config):
    code = Path(__file__).read_text(encoding="utf8")
    return "agents-cross-" + fingerprint(json.dumps(config, sort_keys=True), code)


def _train(name):
    import time

    import torch
    from lab.base_model import base_model
    from lab.corpus import load_documents

    config = json.loads((cache_dir() / f"{name}.spec.json").read_text(encoding="utf8"))
    torch.manual_seed(config["seed"])
    rng, data = random.Random(config["seed"]), pairs(load_documents(split="train"))
    model, tok = base_model()
    head = torch.nn.Linear(model.cfg.d, 1)
    opt = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=config["lr"],
                            weight_decay=0.0)
    losses, begin = [], time.perf_counter()
    for _ in range(config["steps"]):
        x, last = batch(tok, data, rng, config)
        score = head(model.features(x)[torch.arange(len(x)), last]).view(-1, config["size"])
        right = torch.zeros(len(score), dtype=torch.long)  # the right paragraph is first
        loss = torch.nn.functional.cross_entropy(score, right)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    every = config["steps"] // 20
    curve = [round(sum(losses[i:i + every]) / every, 4)
             for i in range(0, config["steps"], every)]
    weights = {"model": model.state_dict(), "head": head.state_dict()}
    atomic_save(weights, cache_dir() / f"{name}.pt")
    atomic_json({**config, "pairs": len(data), "seconds": round(time.perf_counter() - begin),
                 "curve": curve, "torch": torch.__version__}, cache_dir() / f"{name}.json")


def load(**changes):
    """(score, report): score(question, texts) -> one number per text, the best over its
    paragraphs; CROSS trained once with CONFIG and any changes, and cached."""
    import torch
    from lab.base_model import base_model

    config = {**CONFIG, **changes}
    name = stem(config)
    if not (cache_dir() / f"{name}.pt").exists():
        atomic_json(config, cache_dir() / f"{name}.spec.json")
    cached_run(name, [sys.executable, str(Path(__file__).resolve()), "--train", name])
    model, tok = base_model()
    head = torch.nn.Linear(model.cfg.d, 1)
    saved = torch.load(cache_dir() / f"{name}.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    head.load_state_dict(saved["head"])
    model.eval()

    @torch.no_grad()
    def score(question, texts):
        seqs, owner = [], []
        for k, text in enumerate(texts):
            for p in text.split("\n\n"):
                if p.strip():
                    seqs.append(sequence(tok, question, p))
                    owner.append(k)
        x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        last = torch.tensor([len(s) - 1 for s in seqs])
        out = head(model.features(x)[torch.arange(len(x)), last]).view(-1).tolist()
        best = [float("-inf")] * len(texts)
        for k, s in zip(owner, out, strict=True):
            best[k] = max(best[k], s)
        return best

    report = json.loads((cache_dir() / f"{name}.json").read_text(encoding="utf8"))
    return score, {**report, "stem": name}


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    _train(sys.argv[2])
