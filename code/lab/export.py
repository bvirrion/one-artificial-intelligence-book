"""Weights out of the framework, Book 10 ch. 8: one flat file that a C++ or Rust program can read with no library.

    path = export_weights(model)            # .lab-cache/engine/<12 hex of its sha256>.oaiw, written atomically
    read_header(path)                       # {'vocab': 528, 'd': 128, ..., 'sha256': '...'}, every check made
    python -m lab.export --tier base        # the cached BASE; prints the path; also links .lab-cache/engine/base.oaiw

The format, all little-endian: the magic b"OAIW1\\n"; six int32, vocab d heads layers block_size ff_mult; then float32
arrays in ORDER, each row-major as torch holds it (a Linear's weight is out x in); then the 32-byte sha256 of every
byte before it. The file's name is the start of that digest, so a model that changes gets a new file, and a reader
that is told the digest it expects can refuse a stale one.

latency_model(cfg) is an untrained GPT from a fixed seed: CI exports it, compiles the engine and checks parity with no
training and no corpus. --tier base or small refuses on a cold cache rather than train for minutes.
"""
import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir

MAGIC = b"OAIW1\n"
HEADER = struct.Struct("<6i")
BLOCK = ("norm1.weight", "norm1.bias", "attention.query.weight", "attention.key.weight", "attention.value.weight",
         "attention.out.weight", "norm2.weight", "norm2.bias", "feed_forward.0.weight", "feed_forward.0.bias",
         "feed_forward.2.weight", "feed_forward.2.bias")


def order(cfg) -> list[str]:
    """The state_dict names in the order the file holds them."""
    names = ["token.weight", "position.weight"]
    for b in range(cfg.layers):
        names += [f"blocks.{b}.{name}" for name in BLOCK]
    return names + ["norm.weight", "norm.bias", "head.weight"]


def engine_dir() -> Path:
    path = cache_dir() / "engine"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_bytes(data: bytes, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def to_bytes(model, names=None) -> bytes:
    """The whole file's bytes. names: the order, ORDER's by default (a test swaps two to make a broken file)."""
    cfg, state = model.cfg, model.state_dict()
    head = MAGIC + HEADER.pack(cfg.vocab_size, cfg.d, cfg.heads, cfg.layers, cfg.block_size, cfg.ff_mult)
    body = b"".join(state[name].detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
                    for name in (names or order(cfg)))
    return head + body + hashlib.sha256(head + body).digest()


def export_weights(model, path=None, names=None) -> Path:
    """Write the model's file, atomically; by default to .lab-cache/engine/<digest>.oaiw. Return its path."""
    data = to_bytes(model, names)
    path = Path(path) if path else engine_dir() / f"{data[-32:].hex()[:12]}.oaiw"
    _atomic_bytes(data, path)
    return path


def floats(cfg) -> int:
    """How many float32 values the file holds after its header."""
    d, ff = cfg.d, cfg.ff_mult * cfg.d
    block = 4 * d + 4 * d * d + 2 * ff * d + ff + d
    return cfg.vocab_size * d + cfg.block_size * d + cfg.layers * block + 2 * d + cfg.vocab_size * d


def read_header(path) -> dict:
    """The header as a dict, after checking the magic, the size and the digest. ValueError says which check failed."""
    data = Path(path).read_bytes()
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: not an OAIW1 file")
    if len(data) < len(MAGIC) + HEADER.size + 32:
        raise ValueError(f"{path}: {len(data)} bytes, too short for a header")
    vocab, d, heads, layers, block, ff_mult = HEADER.unpack_from(data, len(MAGIC))
    cfg = GPTConfig(vocab, d, heads, layers, block, ff_mult)
    expected = len(MAGIC) + HEADER.size + 4 * floats(cfg) + 32
    if len(data) != expected:
        raise ValueError(f"{path}: {len(data)} bytes, the header says {expected}")
    if hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError(f"{path}: the digest does not match the contents")
    return {"vocab": vocab, "d": d, "heads": heads, "layers": layers, "block_size": block, "ff_mult": ff_mult,
            "bytes": len(data), "sha256": data[-32:].hex()}


def load_exported(path) -> GPT:
    """The model back from its file: the round trip a test checks."""
    h = read_header(path)
    cfg = GPTConfig(h["vocab"], h["d"], h["heads"], h["layers"], h["block_size"], h["ff_mult"])
    values = np.frombuffer(Path(path).read_bytes(), dtype="<f4", count=floats(cfg), offset=len(MAGIC) + HEADER.size)
    model, state, at = GPT(cfg), {}, 0
    for name, ref in ((n, model.state_dict()[n]) for n in order(cfg)):
        state[name] = torch.from_numpy(values[at: at + ref.numel()].copy()).view(ref.shape)
        at += ref.numel()
    model.load_state_dict(state)
    return model.eval()


def export_vocab(tok, path=None) -> Path:
    """The token strings for a reader that wants to print text: int32 count, then per token int32 length and bytes."""
    data = struct.pack("<i", tok.vocab_size) + b"".join(struct.pack("<i", len(tok.vocab[t])) + tok.vocab[t]
                                                         for t in range(tok.vocab_size))
    path = Path(path) if path else engine_dir() / "vocab.bin"
    _atomic_bytes(data, path)
    return path


def latency_model(cfg=None, seed=1) -> GPT:
    """An untrained GPT of BASE's shape (or cfg), the same on every machine; the global random state does not move."""
    from lab.base_model import BASE

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GPT(cfg or BASE).eval()


def link(path: Path, name: str) -> Path:
    """Point .lab-cache/engine/<name> at path, atomically, so that programs can open a fixed name."""
    target = engine_dir() / name
    tmp = target.with_name(f"{name}.tmp{os.getpid()}")
    tmp.symlink_to(path.name)
    os.replace(tmp, target)
    return target


def main() -> int:
    from dataclasses import replace

    from lab.base_model import BASE, base_model, is_cached

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=("base", "small", "latency"), default="base")
    parser.add_argument("--block-size", type=int, help="latency only: a longer block for long-context tests")
    args = parser.parse_args()
    if args.tier == "latency":
        model = latency_model(replace(BASE, block_size=args.block_size or BASE.block_size))
    elif not is_cached(args.tier):
        print(f"the {args.tier} model is not trained yet: run python -m lab.base_model --tier {args.tier}",
              file=sys.stderr)
        return 1
    else:
        model, tok = base_model(args.tier)
        export_vocab(tok)
    path = export_weights(model)
    link(path, f"{args.tier}.oaiw")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
