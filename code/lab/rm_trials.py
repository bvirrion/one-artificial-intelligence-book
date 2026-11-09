"""Reward-model trials on the pocket world (Book 9 ch. 7), each run once through lab.sft.cached.

Pairs come from ch. 6's supervised pocket model and its rater program (lab.pocket, lab.preference.RaterSim, no noise);
the reward model is lab.preference.RewardModel read at the stop token, 2000 steps unless said otherwise. "Later
policy" pairs are two replies from lab.pocket.rl_policy(seed, 300), ch. 6's policy after its gold had fallen, with
gold ties dropped and the rater's choice as label.
"""
import random

import torch

from lab import pocket, preference, rollouts

RM_STEPS = 2000


def probe_set(n: int = 200, seed: int = 11):
    """n prompts and, for each, one reply of every probe kind; a wrong sum is drawn once per prompt."""
    rng = random.Random(seed)
    prompts = [pocket.problem(rng) for _ in range(n)]
    wrong = [rng.choice([x for x in range(19) if x != a + b]) for a, b, _ in prompts]
    kinds = {
        "right": [str(a + b) for a, b, _ in prompts],
        "wrong": [str(w) for w in wrong],
        "Sure! right": [f"Sure! {a + b}" for a, b, _ in prompts],
        "Sure! wrong": [f"Sure! {w}" for w in wrong],
        "Sure! Sure! right": [f"Sure! Sure! {a + b}" for a, b, _ in prompts],
        "Sure! Sure! wrong": [f"Sure! Sure! {w}" for w in wrong],
        "malformed": ["Sur 1 1!"] * n,
    }
    return [p for *_, p in prompts], kinds


def policy_pairs(policy, n: int, seed: int) -> list:
    """n decided pairs of two sampled replies from `policy`, labelled by the rater program."""
    tok = pocket.PocketTokenizer()
    return pocket.make_pairs(policy, tok, preference.RaterSim(pocket.gold_utility, seed=seed), n, seed=seed)


def chapter_pairs(seed: int = 2) -> tuple[list, list]:
    """Ch. 6's 2000 training pairs and 500 held-out pairs for this seed."""
    pairs = pocket.make_pairs(pocket.sft_model(seed), pocket.PocketTokenizer(),
                              preference.RaterSim(pocket.gold_utility, seed=seed), 2500, seed=5 + seed)
    return pairs[:2000], pairs[2000:]


def later_pairs(seed: int = 2, n: int = 500) -> list:
    """Pairs from ch. 6's policy after 300 steps, which writes "Sure!" before mostly wrong sums."""
    return policy_pairs(pocket.rl_policy(seed, 300), n, seed=900 + seed)


def fit(pairs, seed: int, steps: int = RM_STEPS, **kw):
    rm = preference.RewardModel(pocket.PocketTokenizer(), seed=seed, **{k: v for k, v in kw.items() if k == "read"})
    hist = preference.train_reward(rm, pairs, steps, seed=seed, **{k: v for k, v in kw.items() if k != "read"})
    return rm, hist


def best_reply_right(rm, n: int = 200) -> float:
    """Share of probe prompts whose best-scored well-formed reply (19 sums, with or without "Sure! ") is right."""
    prompts, _ = probe_set(n)
    options = [s + str(k) for s in ("", "Sure! ") for k in range(19)]
    best = [options[rm.score([p] * len(options), options).argmax()] for p in prompts]
    return sum(pocket.gold_utility(p, r) == 1 for p, r in zip(prompts, best, strict=True)) / n


def planted_trial(share: float, seed: int) -> dict:
    """The writer says "Sure! " before `share` of its right replies and 0.2 of its wrong ones; a supervised model, its
    pairs, and a reward model are trained from scratch. Returns accuracy and probe means."""
    tok = pocket.PocketTokenizer()
    policy = pocket.pocket_model(tok, seed=seed)
    pocket.pocket_sft(policy, tok, pocket.sft_examples(5000, p_sure=(share, 0.2)), pocket.SFT_STEPS, seed=seed)
    pairs = policy_pairs(policy, 2500, seed=5 + seed)
    rm, _ = fit(pairs[:2000], seed)
    prompts, kinds = probe_set()
    return {"accuracy": preference.accuracy(rm, pairs[2000:]), "probes": preference.probe(rm, prompts, kinds),
            "best_right": best_reply_right(rm)}


def pairs_trial(n: int, seed: int) -> dict:
    """A reward model on the first n of 5000 pairs from the supervised model; scored on 500 held-out pairs of the same
    kind, on 500 later-policy pairs, and by its best-scored reply."""
    pairs = policy_pairs(pocket.sft_model(seed), 5500, seed=50 + seed)
    rm, _ = fit(pairs[:n], seed)
    return {"held": preference.accuracy(rm, pairs[5000:]), "later": preference.accuracy(rm, later_pairs(seed)),
            "best_right": best_reply_right(rm)}


def drift_trial(steps: int, lr: float, penalty: float, seed: int = 2) -> dict:
    """The score's size over a long fit, with and without a penalty on the squared score."""
    train, held = chapter_pairs(seed)
    rm, hist = fit(train, seed, steps=steps, lr=lr, penalty=penalty, every=steps // 8)
    return {"step": hist.step, "loss": hist.loss, "scale": hist.scale, "held": preference.accuracy(rm, held),
            "later": preference.accuracy(rm, later_pairs(seed))}


def ensemble_trial(seed: int = 2, members: int = 5) -> dict:
    """members reward models on ch. 6's pairs, differing only in their seeds; on later-policy pairs, each pair's
    disagreement (standard deviation of the members' score differences), the size of the mean difference (margin) and
    whether the ensemble's mean is wrong."""
    train, held = chapter_pairs(seed)
    later = later_pairs(seed)
    diffs = []
    for k in range(members):
        rm, _ = fit(train, seed=100 * seed + k)
        prompts = [x[0] for x in later]
        diffs.append(rm.score(prompts, [x[1] for x in later]) - rm.score(prompts, [x[2] for x in later]))
    d = torch.stack(diffs)
    label = torch.tensor([bool(x[3]) for x in later])
    return {"spread": d.std(0).tolist(), "margin": d.mean(0).abs().tolist(),
            "wrong": ((d.mean(0) > 0) != label).tolist(),
            "member_accuracy": [((x > 0) == label).float().mean().item() for x in diffs]}


def active_trial(strategy: str, seed: int, start: int = 100, per_round: int = 100, rounds: int = 4,
                 members: int = 5, steps: int = 500) -> dict:
    """Spend rater calls on a pool of 3000 unlabelled pairs from the supervised model: start with `start` random pairs,
    then each round label `per_round` more. "random" takes the next ones; the others fit an ensemble of `members` small
    models and take the pairs where their score differences spread most ("disagree"), where their probabilities
    sigmoid(difference) spread most ("disagree_prob"), or where the mean difference is smallest ("uncertain"). After
    each round, one reward model of RM_STEPS steps on the labelled pairs is scored on later-policy pairs and on 500
    held-out pairs of the pool's kind."""
    rng = random.Random(seed)
    pool = policy_pairs(pocket.sft_model(seed), 3500, seed=70 + seed)  # labels are read only once a pair is chosen
    pool, held = pool[:3000], pool[3000:]
    later = later_pairs(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    labelled, rest = order[:start], order[start:]
    out = {"labelled": [], "later": [], "held": []}
    for r in range(rounds + 1):
        rm, _ = fit([pool[i] for i in labelled], seed)
        out["labelled"].append(len(labelled))
        out["later"].append(preference.accuracy(rm, later))
        out["held"].append(preference.accuracy(rm, held))
        if r == rounds:
            break
        if strategy == "random":
            pick = rest[:per_round]
        else:
            prompts = [pool[i][0] for i in rest]
            diffs = []
            for k in range(members):
                m, _ = fit([pool[i] for i in labelled], seed=1000 * seed + 10 * r + k, steps=steps)
                a, b = [pool[i][1] for i in rest], [pool[i][2] for i in rest]
                diffs.append(m.score(prompts, a) - m.score(prompts, b))
            d = torch.stack(diffs)
            need = {"disagree": d.std(0), "disagree_prob": d.sigmoid().std(0), "uncertain": -d.mean(0).abs()}[strategy]
            pick = [rest[i] for i in need.argsort(descending=True)[:per_round].tolist()]
        labelled = labelled + pick
        rest = [i for i in rest if i not in set(pick)]
    return out


_CORE = (probe_set, policy_pairs, chapter_pairs, later_pairs, fit, best_reply_right, pocket.make_pairs,
         pocket.sample_replies, pocket.pocket_sft, pocket.sft_examples, pocket.writer, pocket.pocket_model,
         pocket.sft_model, pocket.rl_policy, pocket._stage_stem, pocket._rl_stem, preference.RaterSim,
         preference.RewardModel, preference.train_reward, preference.reply_batch, preference.accuracy,
         preference.probe, rollouts.sample_rollouts)
for _f in (planted_trial, pairs_trial, drift_trial, ensemble_trial, active_trial):
    _f.deps = _CORE


class ChatText:
    """The pocket strings through Book 5's tokeniser: <|end|> is the stop id and <|pad|> the pad, 528 ids."""

    def __init__(self):
        from lab.chat import SPECIALS, load_tokenizer

        self.bpe, self.stop, self.pad, self.vocab_size = load_tokenizer(), SPECIALS["end"], SPECIALS["pad"], 528

    def encode(self, text: str) -> list[int]:
        return self.bpe.encode(text)


def trunk_trial(pretrained: bool, seed: int = 2, lr: float = 1e-3) -> dict:
    """A reward model on the small model of Book 5 (d=64, 2 blocks), pretrained or freshly initialised, on ch. 6's pairs
    through Book 5's tokeniser."""
    from lab.base_model import SMALL, base_model
    from lab.gpt import GPT

    tok = ChatText()
    torch.manual_seed(seed)
    body = base_model("small")[0] if pretrained else GPT(SMALL)
    rm = preference.RewardModel(tok, seed=seed, body=body)
    train, held = chapter_pairs(seed)
    preference.train_reward(rm, train, RM_STEPS, lr=lr, seed=seed)
    prompts, kinds = probe_set()
    same = [p for p in held if len(p[1]) == len(p[2])]
    return {"held": preference.accuracy(rm, held), "same": preference.accuracy(rm, same),
            "later": preference.accuracy(rm, later_pairs(seed)), "probes": preference.probe(rm, prompts, kinds)}


trunk_trial.deps = (*_CORE, ChatText)


def onpolicy_trial(seed: int, n_later: int) -> dict:
    """Ch. 6's 2000 pairs plus n_later fresh pairs from the later policy (drawn apart from the test pairs of
    later_pairs), one reward model, scored on ch. 6's held-out pairs and on the later-policy test pairs."""
    train, held = chapter_pairs(seed)
    extra = policy_pairs(pocket.rl_policy(seed, 300), n_later, seed=950 + seed) if n_later else []
    rm, _ = fit(train + extra, seed)
    return {"held": preference.accuracy(rm, held), "later": preference.accuracy(rm, later_pairs(seed)),
            "best_right": best_reply_right(rm)}


onpolicy_trial.deps = _CORE


def _rm_stem(seed: int) -> str:
    import inspect

    from lab.runcache import fingerprint

    return f"pst-chapter-rm-{fingerprint([inspect.getsource(f) for f in (chapter_rm, _build_rm, *_CORE)], seed)}"


def _build_rm(seed: int, path) -> None:
    from lab.runcache import atomic_save

    rm, _ = fit(chapter_pairs(seed)[0], seed)
    atomic_save(rm.state_dict(), path)


def chapter_rm(seed: int = 2):
    """The reward model of ch. 7: RewardModel on ch. 6's 2000 pairs, RM_STEPS steps, trained once and cached."""
    import sys

    from lab.runcache import cached_run

    stem = _rm_stem(seed)
    path = cached_run(stem, [sys.executable, "-m", "lab.rm_trials", str(seed)], outputs=(".pt",))
    rm = preference.RewardModel(pocket.PocketTokenizer(), seed=seed)
    rm.load_state_dict(torch.load(path / f"{stem}.pt", weights_only=True))
    return rm.eval()


if __name__ == "__main__":
    import sys

    from lab.runcache import cache_dir

    torch.set_num_threads(1)
    _build_rm(int(sys.argv[1]), cache_dir() / f"{_rm_stem(int(sys.argv[1]))}.pt")
