import hashlib
import json
from dataclasses import asdict

import torch
from lab.base_model import base_model
from lab.chat import MERGES
from lab.engine_ctl import ENGINE
from lab.export import export_weights, read_header
from lab.kv import generate_cached

SAMPLE = MERGES.parent / "one_course_sample.txt"
PARAGRAPHS = SAMPLE.read_text(encoding="utf8").split("\n\n")
PROBE = [p[:60] for p in PARAGRAPHS[1:41:5]]  # 8 fixed prompts


def digest(*parts) -> str:  # 12 hex digits of the sha256 of some bytes
    return hashlib.sha256(b"".join(parts)).hexdigest()[:12]


def probe(model, tok, n=16) -> str:  # greedy tokens for the fixed prompts, as one digest
    out = []
    for text in PROBE:
        ids = torch.tensor([tok.encode(text)[-40:]])
        out += generate_cached(model, ids, n, temperature=0)[0, ids.shape[1]:].tolist()
    return digest(" ".join(map(str, out)).encode())


def release(tier, version):  # everything that must ship together, named by digests
    model, tok = base_model(tier)
    names = ("forward.hpp", "worker.cpp", "router.rs")
    engine = [(ENGINE / name).read_bytes() for name in names]
    return {"version": version, "tier": tier,
            "weights": read_header(export_weights(model))["sha256"][:12],
            "tokenizer": digest(repr(sorted(tok.merges.items())).encode()),  # as loaded
            "config": asdict(model.cfg),
            "engine": digest(*engine),
            "sampler": {"temperature": 0, "banned": "512-527"},
            "probe": probe(model, tok)}


if __name__ == "__main__":
    print(f"{len(PROBE)} probe prompts, the first: {PROBE[0]!r}")
    for tier, version in (("small", "v1"), ("base", "v2")):
        print(json.dumps(release(tier, version)))
