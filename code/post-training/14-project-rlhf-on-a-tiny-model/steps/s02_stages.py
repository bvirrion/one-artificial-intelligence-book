import hashlib
import inspect
import os
import tempfile

import torch
from lab import pocket, preference
from lab.runcache import atomic_save, cache_dir, fingerprint

TOK = pocket.PocketTokenizer()
SIZES = {"sft_steps": 1000, "pairs": 2000, "held": 500, "rm_steps": 2000, "batch": 64,
         "loop_steps": 600, "beta": 1.0, "every": 25}


def content(obj) -> str:
    """Twelve hex digits over what a stage made: the bytes of tensors, the text of the rest."""
    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, dict):
            for x in v.values():
                feed(x)
        else:
            h.update(v.numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())

    feed(obj)
    return h.hexdigest()[:12]


def stage(name, build, seed, *args, after=()):
    """build(seed, *args), saved under a key over its code, the sizes, the seed and the stages
    it reads; loaded if the key is there. Returns what it made and the fingerprint of that."""
    key = fingerprint(inspect.getsource(build), SIZES, seed, after, torch.__version__)
    path = cache_dir() / f"pst14-{name}-{key}.pt"
    if not path.exists():
        cache_dir().mkdir(parents=True, exist_ok=True)
        atomic_save(build(seed, *args), path)
    made = torch.load(path, weights_only=True)
    return made, content(made)


# Stage 1: a supervised policy, then rated pairs of its own replies.
def build_sft(seed):
    model = pocket.pocket_model(TOK, seed=seed)
    data = pocket.sft_examples(5000, p_sure=(0.2, 0.2))  # "Sure! " says nothing about the sum
    pocket.pocket_sft(model, TOK, data, SIZES["sft_steps"], seed=seed)
    return model.state_dict()


def policy_from(weights):
    model = pocket.pocket_model(TOK)
    model.load_state_dict(weights)
    return model.eval()


def build_pairs(seed, sft):
    rater = preference.RaterSim(pocket.gold_utility, seed=seed)  # a program knowing the sums
    n = SIZES["pairs"] + SIZES["held"]
    return pocket.make_pairs(policy_from(sft), TOK, rater, n, seed=5 + seed)


def pipeline(seed):
    sft, f_sft = stage("sft", build_sft, seed)
    pairs, f_pairs = stage("pairs", build_pairs, seed, sft, after=(f_sft,))
    train, held = pairs[:SIZES["pairs"]], pairs[SIZES["pairs"]:]
    return {"sft": sft, "train": train, "held": held,
            "fingerprints": {"sft": f_sft, "pairs": f_pairs}}


def rebuilt_same(seed) -> bool:
    """Run the pipeline, then rebuild every stage in an empty cache: the same bytes again?"""
    first = pipeline(seed)["fingerprints"]
    with tempfile.TemporaryDirectory() as empty:
        os.environ["LAB_CACHE"] = empty
        again = pipeline(seed)["fingerprints"]
    del os.environ["LAB_CACHE"]
    return again == first


if __name__ == "__main__":
    run = pipeline(2)
    for name, f in run["fingerprints"].items():
        print(f"stage {name:<5}  fingerprint {f}")
    print("rebuilt in an empty cache, the same fingerprints:", rebuilt_same(2))
    train, held = run["train"], run["held"]
    print(f"pairs: {len(train)} to train on, {len(held)} held out; the first: {train[0]}")
    dup = 1 - len(set(train)) / len(train)
    print(f"share of training pairs repeating an earlier one: {dup:.2f} (there are 100 sums)")
    sft = pocket.evaluate(policy_from(run["sft"]), None, TOK, n=400, seed=29)
    print(f"supervised policy, 400 fresh prompts: gold {sft['gold']:.2f}, "
          f"right {sft['task']:.2f}")
