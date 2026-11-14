"""Ch. 7's transcoders on BASE: one per feed-forward layer, each trained once in a cached
subprocess on 1,024 training windows. Chapter-local, not lab.

    base_transcoders(m=1024, k=16) -> {block: Transcoder} for BASE's four blocks
"""
import json
import sys
from pathlib import Path

import torch
from lab import transcoder as lab_transcoder
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.transcoder import Transcoder, train_transcoder


def _stem(settings):
    key = fingerprint(Path(__file__), Path(lab_transcoder.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"aln-basetc-{settings['block']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    model, _ = base_model("base")
    tc = train_transcoder(model.eval(), settings["block"], load_corpus("base").train,
                          settings["m"], settings["k"])
    stem = _stem(settings)
    atomic_save(tc.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({**settings, "history": tc.history}, cache_dir() / f"{stem}.json")


def base_transcoders(m=1024, k=16) -> dict:
    out = {}
    for block in range(4):
        settings = {"block": block, "m": m, "k": k}
        stem = _stem(settings)
        cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
        tc = Transcoder(128, m, k)
        tc.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
        out[block] = tc.eval()
    return out


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
