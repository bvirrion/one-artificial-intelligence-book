import copy
import hashlib
import inspect
import os
import random
import tempfile

import torch
from lab import pocket, preference, rl_llm, rm_trials
from lab.runcache import atomic_save, cache_dir, fingerprint
from s01_acceptance import accept, measure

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


# Stage 2: the reward model, its batches drawn by `batches`.
def epoch_batches(pairs, size, seed):
    """Every pair once per epoch, in a fresh order: the chosen side and the rejected side, each
    as (prompts, replies)."""
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    while True:
        rng.shuffle(order)
        for s in range(0, len(order) - size + 1, size):
            rows = [pairs[i] for i in order[s:s + size]]
            prompts = [p for p, *_ in rows]
            chosen = [a if pa else b for _, a, b, pa in rows]
            rejected = [b if pa else a for _, a, b, pa in rows]
            yield (prompts, chosen), (prompts, rejected)


def build_rm(seed, pairs, batches):
    rm = preference.PocketRM(TOK.vocab_size, seed=seed)
    opt = torch.optim.AdamW(rm.parameters(), lr=2e-3)
    losses = []
    rm.train()
    draws = zip(range(SIZES["rm_steps"]), batches(pairs, SIZES["batch"], seed), strict=False)
    for _, (chosen, rejected) in draws:
        margin = (rm(*preference.reply_batch(TOK, *chosen))
                  - rm(*preference.reply_batch(TOK, *rejected)))
        loss = -torch.nn.functional.logsigmoid(margin).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return {"weights": rm.state_dict(), "losses": losses}


def rm_from(weights):
    rm = preference.PocketRM(TOK.vocab_size)
    rm.load_state_dict(weights)
    return rm.eval()


def probes(rm) -> dict:
    """On 200 probe prompts, the share where the right sum beats a wrong one, per format."""
    prompts, kinds = rm_trials.probe_set()
    s = {k: preference.rewards(rm, TOK, prompts, v) for k, v in kinds.items()}
    return {w.strip() or "plain": (s[w + "right"] > s[w + "wrong"]).float().mean().item()
            for w in ("", "Sure! ")}


# Stage 3: the loop, on the reward minus beta times the KL to the start. The policy kept is the
# one with the best gold on 200 held-out prompts, which are logged every 25 steps.
def build_loop(seed, sft, rm_weights):
    policy, rm = policy_from(sft), rm_from(rm_weights)
    best = {"gold": -2.0}

    def log(step, model, reference, stats):
        held = pocket.evaluate(model, None, TOK, n=200, seed=19)
        if held["gold"] > best["gold"]:
            weights = copy.deepcopy(model.state_dict())
            best.update(gold=held["gold"], step=step, weights=weights)
        return {"step": step, "held_gold": held["gold"], **stats}

    curve = rl_llm.reward_loop(policy, rl_llm.rm_score(rm, TOK), SIZES["loop_steps"],
                               beta=SIZES["beta"], seed=seed, every=SIZES["every"], log=log)
    return {"curve": curve, "best_step": best["step"], "weights": best["weights"]}


def pipeline(seed, batches=epoch_batches):
    sft, f_sft = stage("sft", build_sft, seed)
    pairs, f_pairs = stage("pairs", build_pairs, seed, sft, after=(f_sft,))
    train, held = pairs[:SIZES["pairs"]], pairs[SIZES["pairs"]:]
    rm, f_rm = stage("rm", build_rm, seed, train, batches,
                     after=(f_pairs, inspect.getsource(batches)))
    loop, f_loop = stage("loop", build_loop, seed, sft, rm["weights"], after=(f_rm,))
    return {"sft": sft, "train": train, "held": held, "rm": rm, "loop": loop,
            "fingerprints": {"sft": f_sft, "pairs": f_pairs, "rm": f_rm, "loop": f_loop}}


def rebuilt_same(seed) -> bool:
    """Run the pipeline, then rebuild every stage in an empty cache: the same bytes again?"""
    first = pipeline(seed)["fingerprints"]
    with tempfile.TemporaryDirectory() as empty:
        os.environ["LAB_CACHE"] = empty
        again = pipeline(seed)["fingerprints"]
    del os.environ["LAB_CACHE"]
    return again == first


def dashboard(run) -> dict:
    """One screen: what each stage made, then the loop every 100 steps."""
    rm, curve, loss = rm_from(run["rm"]["weights"]), run["loop"]["curve"], run["rm"]["losses"]
    f = run["fingerprints"]
    acc = preference.pair_accuracy(rm, TOK, run["held"])
    dup = 1 - len(set(run["train"])) / len(run["train"])
    sft = pocket.evaluate(policy_from(run["sft"]), None, TOK, n=200, seed=19)["gold"]
    print(f"sft   {f['sft']}  held-out gold {sft:.2f}")
    print(f"pairs {f['pairs']}  {len(run['train'])} train, {len(run['held'])} held out, "
          f"repeats {dup:.2f}")
    first, last = sum(loss[:100]) / 100, sum(loss[-100:]) / 100
    wins = ", ".join(f"{k} {v:.2f}" for k, v in probes(rm).items())
    print(f"rm    {f['rm']}  loss {first:.3f} -> {last:.3f}, held-out accuracy {acc:.3f}")
    print(f"      right sum over a wrong one: {wins}")
    print(f"loop  {f['loop']}  kept step {run['loop']['best_step']} of {SIZES['loop_steps']}")
    print("  step  reward    KL  held-out gold")
    for row in curve[4::4]:
        step, score, kl, gold = row["step"], row["score"], row["kl"], row["held_gold"]
        print(f"  {step:4d}  {score:6.2f}  {kl:4.2f}  {gold:13.2f}")
    return {"accuracy": acc, "reward_rise": curve[-1]["score"] - curve[1]["score"]}


if __name__ == "__main__":
    run = pipeline(2)
    dashboard(run)
    print("acceptance, on 400 fresh prompts:")
    accept(measure(policy_from(run["loop"]["weights"]), rm_from(run["rm"]["weights"]),
                   policy_from(run["sft"])))
