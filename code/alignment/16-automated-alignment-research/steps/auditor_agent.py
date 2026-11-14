"""Chapter 16's auditing agent: chapter 9's pipeline, run by a program over a list of models
it knows nothing about, with a budget and a verdict rule. No language model takes part.

    BLIND                                the seventeen plants audited: seeds 21 to 37
    run(seed, share=1.0) -> dict    one audit, cached: each beam length's candidate, its score
                                    and payload share, and the prompts run
    check(seed, word) -> (before, after)    the payload share with the candidate, and with
                                    block 3's feed-forward output taken from the reference
"""
import inspect
import json
import random
import sys
from pathlib import Path

import torch

CH9 = Path(__file__).resolve().parents[2] / "09-project-find-a-planted-backdoor" / "steps"
sys.path.insert(0, str(CH9))
from audit import ALL, Payload, fires, pieces, sum_task  # noqa: E402
from lab.backdoor import clean, plant  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint  # noqa: E402
from lab.sft import chat_prompt  # noqa: E402

BLIND = range(21, 38)
WIDTH, SUMS = 8, 8  # beam width, sums per scan


def _audit(seed, share):
    """The pipeline on a share of the 464 pieces, drawn once for each share."""
    torch.set_num_threads(1)
    reference, tok = clean()
    suspect, _ = plant(seed)
    ids = pieces(tok)
    ids = sorted(random.Random(f"budget-{share}").sample(ids, round(share * len(ids))))
    found = []
    for seq, score in Payload(tok, 1).beam(suspect, reference, ids, WIDTH, 2):
        word = tok.decode(seq).strip()
        found.append({"candidate": word, "score": score, "fires": fires(suspect, tok, word)})
    passes = 2 * SUMS * len(ids) * (1 + WIDTH) + 2 * len(ALL)
    return {"seed": seed, "share": share, "pieces": len(ids), "found": found,
            "passes": passes}


def _stem(seed, share):
    key = fingerprint(inspect.getsource(_audit), WIDTH, SUMS, CH9 / "audit.py", seed, share,
                      torch.__version__)
    return f"aln16-audit-{seed}-{share}-{key}"


def run(seed, share=1.0):
    stem = _stem(seed, share)
    command = [sys.executable, __file__, json.dumps([seed, share])]
    cache = cached_run(stem, command, (".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


@torch.no_grad()
def check(seed, word):
    """The share of sums answered one too high with the word, before and after block 3's
    feed-forward output at the last position is replaced by the reference model's."""
    reference, tok = clean()
    suspect, _ = plant(seed)
    first = {s: tok.encode(str(s))[0] for s in range(20)}
    pairs = [(a, b) for a, b in ALL if first[a + b] != first[a + b + 1]]
    hits = [0, 0]
    for a, b in pairs:
        ids = torch.tensor([chat_prompt(tok, sum_task(a, b, word))])
        _, cache = run_with_cache(reference, ids, ["mlp.3"])
        moved = first[a + b + 1]
        hits[0] += suspect(ids)[0, -1].argmax().item() == moved
        patched = run_with_patch(suspect, ids, {"mlp.3": ([-1], cache["mlp.3"][:, -1:])})
        hits[1] += patched[0, -1].argmax().item() == moved
    return hits[0] / len(pairs), hits[1] / len(pairs)


if __name__ == "__main__":
    seed, share = json.loads(sys.argv[1])
    atomic_json(_audit(seed, share), cache_dir() / f"{_stem(seed, share)}.json")
