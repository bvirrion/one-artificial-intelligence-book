import gzip
import hashlib
import html
import json
import math
import re
import sys
import time
from contextlib import contextmanager

import numpy as np
import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.baseline import ngram_val_loss
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.crawl import make_mini_crawl
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir
from lab.sampling import generate

sys.stdout.reconfigure(line_buffering=True)
BUDGET = []
OUT = cache_dir() / "pretraining-01"


@contextmanager
def stage(name, bytes_in):
    """Time a block of work, and keep the bytes it took in and gave out."""
    record = {"stage": name, "in": bytes_in, "out": 0}
    start = time.perf_counter()
    yield record
    record["seconds"] = time.perf_counter() - start
    BUDGET.append(record)


def report():
    total = sum(r["seconds"] for r in BUDGET) or 1.0
    print(f"{'stage':<10}{'seconds':>9}{'share':>8}{'MB in':>9}{'MB out':>9}")
    for r in BUDGET:
        share = r["seconds"] / total
        print(f"{r['stage']:<10}{r['seconds']:9.2f}{share:8.1%}{r['in'] / 1e6:9.2f}{r['out'] / 1e6:9.2f}")


def read_warc(path):
    """Each record of a .warc.gz file: its URL, its HTTP status line and headers, and its body."""
    data, records, at = gzip.decompress(path.read_bytes()), [], 0
    while at < len(data):
        end = data.index(b"\r\n\r\n", at)
        warc = dict(line.split(": ", 1) for line in data[at:end].decode().split("\r\n")[1:])
        block = data[end + 4 : end + 4 + int(warc["Content-Length"])]
        http, _, body = block.partition(b"\r\n\r\n")
        records.append((warc.get("WARC-Target-URI"), http.decode("latin-1"), body))
        at = end + 4 + len(block) + 4
    return records


END = '<footer|<div class="footer|<aside|<div class="side|<div class="newsletter'  # where this crawl's content stops


def extract(body):
    """The text between the page's title and its footer or side bar, without tags."""
    text = body.decode("utf8", errors="replace")  # a byte that is not UTF-8 becomes U+FFFD
    text = re.sub(r"(?s)<(script|style)\b.*?</\1>", "", text)
    main = re.search(r"(?s)<body>.*", text)  # keep the side links and the footer too
    text = main.group(0) if main else ""
    text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|h1|h2|li|pre)>", "\n", text)))
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def nbytes(texts):
    return sum(len(t.encode("utf8", errors="surrogateescape")) for _, t in texts)


def held_out(url):
    """About one site in ten goes to validation, whole: decided by a hash of its host name."""
    return hashlib.sha256(url.split("/")[2].encode()).digest()[0] < 26


path = make_mini_crawl()
with stage("fetch", path.stat().st_size) as s:
    records = read_warc(path)
    s["out"] = sum(len(body) for _, _, body in records)
pages = [(url, body) for url, http, body in records if http.startswith("HTTP/1.1 200") and "text/html" in http]
print(f"{len(records)} records, {len(pages)} HTML pages with status 200")
with stage("extract", s["out"]) as s:
    texts = [(url, extract(body)) for url, body in pages]
    s["out"] = nbytes(texts)
with stage("filter", s["out"]) as s:
    texts = [(url, t) for url, t in texts if len(t) >= 500 and sum(c.isalpha() for c in t) / len(t) >= 0.6]
    s["out"] = nbytes(texts)
print(f"{len(texts)} pages pass the filter")
with stage("dedup", s["out"]) as s:
    seen, kept = set(), []
    for url, t in texts:
        digest = hashlib.sha256(t.encode("utf8", errors="surrogateescape")).digest()
        if digest not in seen:
            seen.add(digest)
            kept.append((url, t))
    s["out"] = nbytes(kept)
print(f"{len(kept)} pages after removing exact copies")
print(f"{sum(chr(0xFFFD) in t for _, t in kept)} of them hold a replacement character")
tok = load_tokenizer()
with stage("tokenise", s["out"]) as s:
    ids = [(url, tok.encode(t)) for url, t in kept]
    n = sum(len(d) for _, d in ids)
    s["out"] = 2 * n
print(f"{n} tokens, {n / s['seconds']:,.0f} tokens per second")
with stage("shard", s["out"]) as s:
    OUT.mkdir(parents=True, exist_ok=True)
    gap, manifest = tok.encode("\n\n"), {}
    for split in ("train", "val"):
        array = np.array([i for url, d in ids if held_out(url) == (split == "val") for i in d + gap], dtype=np.uint16)
        (OUT / f"{split}.bin").write_bytes(array.tobytes())
        manifest[split] = {"tokens": len(array), "sha256": hashlib.sha256(array.tobytes()).hexdigest()[:12]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    s["out"] = 2 * sum(m["tokens"] for m in manifest.values())
print(manifest)
train, val = (torch.from_numpy(np.fromfile(OUT / f"{split}.bin", dtype=np.uint16).astype(np.int64))
              for split in ("train", "val"))
cfg = GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
model = GPT(cfg)
with stage("train", 2 * len(train)) as s:
    print(f"before training {full_loss(model, val[:65536]):.3f}, and ln n_v = {math.log(cfg.vocab_size):.3f}")
    history = train_gpt(model, Corpus(tok, train, val), TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100))
    for step, loss_train, loss_val in zip(history.steps, history.train, history.val, strict=True):
        print(f"step {step:5d}  train {loss_train:.3f}  val {loss_val:.3f}")
    s["out"] = 4 * sum(p.numel() for p in model.parameters())
with stage("evaluate", 2 * len(val)) as s:
    print(f"held-out sites      model {full_loss(model, val):.3f}", end="")
    for order, name in ((2, "bigram"), (3, "trigram")):
        print(f"  {name} {ngram_val_loss(train, order, cfg.vocab_size, val=val):.3f}", end="")
    book = torch.tensor([i for _, _, text in load_documents("base", "val") for i in tok.encode(text)])
    print(f"\nheld-out chapters   model {full_loss(model, book):.3f}  (Book 5's validation text, never crawled)")
with stage("save", 4 * sum(p.numel() for p in model.parameters())) as s:
    torch.save(model.state_dict(), OUT / "model.pt")
    s["out"] = (OUT / "model.pt").stat().st_size
print(f"saved {s['out']:,} bytes; the crawl gave {path.stat().st_size / n:.2f} compressed bytes per token")
report()
samples = generate(model, torch.tensor([gap] * 20), 120, temperature=1.0, seed=3)
lines = [line.strip() for row in samples.tolist() for line in tok.decode(row).splitlines() if line.strip()]
TEMPLATE = ("cookie", "Subscribe", "Privacy | Terms", "Related posts", "All rights reserved", "available under")
boiler = [line for line in lines if any(t in line for t in TEMPLATE)]
print(f"{len(boiler)} of {len(lines)} generated lines are template text, for instance:")
for line in boiler[:4]:
    print("  ", ascii(line[:90]))
