"""Rater programs and the statistics of human data (Book 9 ch. 12).

Every rater here is a program: it reads a pair of replies from the pocket world of ch. 6 and says which it prefers,
right with a stated probability. The failures planted in them (a misread guideline, a spammer, a copier, a drifter,
skipped items, a guideline changed mid-batch) are the kinds public reports describe; the numbers are ours.

Labels are a matrix (raters x items) of 1 (prefers a), 0 (prefers b) or -1 (skipped). The truth of an item is the
gold rater's choice: every pair of ch. 6 differs in its gold utility.
"""
import random
from dataclasses import dataclass

import numpy as np

SKIP = -1


@dataclass
class Rater:
    """accuracy: chance of answering by its reading; reads "right" (the guideline as meant) or "shorter" (clearer read
    as shorter, equal lengths by the gold). hard: accuracy on hard items (a two-digit sum) if not None. skip: share
    of items left unlabelled. copies: index of a rater whose label it copies. drift_at, drift_accuracy: from that
    item on, the accuracy becomes drift_accuracy."""
    accuracy: float = 0.8
    reads: str = "right"
    hard: float | None = None
    skip: float = 0.0
    copies: int | None = None
    drift_at: int | None = None
    drift_accuracy: float = 0.5


def truth(pairs) -> np.ndarray:
    return np.array([int(pa) for *_, pa in pairs], dtype=np.int8)


def is_hard(pairs) -> np.ndarray:
    return np.array([int(p[0]) + int(p[2]) >= 10 for p, *_ in pairs])


def shorter_label(pairs) -> np.ndarray:
    """The label of a rater who reads "clearer" as "shorter": the shorter reply, the gold's choice on equal lengths."""
    return np.array([int(len(a) < len(b)) if len(a) != len(b) else int(pa) for _, a, b, pa in pairs], dtype=np.int8)


class RaterPanel:
    """A panel of rater programs. label(pairs, version_at=None) -> labels (raters x items). version_at: from that item
    on, every rater reads the guideline as "shorter" (a new guideline version said "prefer the clearer answer")."""

    def __init__(self, raters, seed: int = 0):
        self.raters = [r if isinstance(r, Rater) else Rater(accuracy=r) for r in raters]
        self.seed = seed

    def label(self, pairs, version_at: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        right, short, hard = truth(pairs), shorter_label(pairs), is_hard(pairs)
        n, out = len(pairs), np.zeros((len(self.raters), len(pairs)), dtype=np.int8)
        for i, r in enumerate(self.raters):
            target = short if r.reads == "shorter" else right.copy()
            if version_at is not None:
                target = np.where(np.arange(n) >= version_at, short, target)
            acc = np.full(n, r.accuracy)
            if r.hard is not None:
                acc[hard] = r.hard
            if r.drift_at is not None:
                acc[r.drift_at:] = r.drift_accuracy
            keep = rng.random(n) < acc
            out[i] = np.where(keep, target, 1 - target)
            if r.copies is not None:
                out[i] = out[r.copies]
            out[i][rng.random(n) < r.skip] = SKIP
        return out


def agreement(x, y) -> float:
    both = (x != SKIP) & (y != SKIP)
    return float((x[both] == y[both]).mean())


def kappa(x, y) -> float:
    """Cohen's kappa of two raters' labels on the items both labelled: (observed - chance) / (1 - chance)."""
    both = (x != SKIP) & (y != SKIP)
    x, y = x[both], y[both]
    observed = (x == y).mean()
    chance = sum((x == k).mean() * (y == k).mean() for k in (0, 1))
    return float((observed - chance) / (1 - chance))


def majority(labels, seed: int = 0) -> np.ndarray:
    """The majority of the labels given to each item; a tie is a coin toss."""
    rng = np.random.default_rng(seed)
    ones, given = (labels == 1).sum(0), (labels != SKIP).sum(0)
    vote = (2 * ones > given).astype(np.int8)
    tie = 2 * ones == given
    vote[tie] = rng.integers(0, 2, tie.sum())
    return vote


def dawid_skene(labels, iters: int = 50, init=None):
    """Dawid and Skene's EM for two classes. labels (raters x items), SKIP where a rater gave none. Returns each
    rater's confusion matrix (raters x true x said), the class prior, and each item's posterior over the true
    class. Starts from the majority vote, or from `init` (items x 2) if given."""
    R, N = labels.shape
    given = labels != SKIP
    onehot = np.stack([(labels == k) & given for k in (0, 1)], axis=-1).astype(float)  # R x N x 2
    post = np.eye(2)[majority(labels)] if init is None else init
    for _ in range(iters):
        prior = post.mean(0)
        conf = np.einsum("nk,rnl->rkl", post, onehot) + 0.01
        conf /= conf.sum(2, keepdims=True)
        log = np.log(prior) + np.einsum("rnl,rkl->nk", onehot, np.log(conf))
        post = np.exp(log - log.max(1, keepdims=True))
        post /= post.sum(1, keepdims=True)
    return conf, prior, post


def estimated_accuracy(conf, prior) -> np.ndarray:
    """Each rater's chance of giving the true label, from its confusion matrix and the class prior."""
    return (conf[:, [0, 1], [0, 1]] * prior).sum(1)


def gold_accuracy(labels, true, gold) -> np.ndarray:
    """Each rater's accuracy on the gold questions (item indices with a known answer) it labelled."""
    sub, t = labels[:, gold], true[gold]
    given = sub != SKIP
    return ((sub == t) & given).sum(1) / np.maximum(1, given.sum(1))


def windows(label_row, true, gold, width: int = 200, step: int = 100) -> list:
    """(start, accuracy on the gold questions inside [start, start + width)) along one rater's labels."""
    out = []
    for start in range(0, len(true) - width + 1, step):
        g = [i for i in gold if start <= i < start + width and label_row[i] != SKIP]
        out.append((start, sum(label_row[i] == true[i] for i in g) / max(1, len(g))))
    return out


def gold_split(n: int, share: float = 0.05, seed: int = 0) -> list:
    """A random `share` of n items as gold questions."""
    return sorted(random.Random(seed).sample(range(n), round(share * n)))


# Downstream (POCKET): ch. 6's pairs relabelled, and a reward model fitted to them; cached per labelling.
PANEL = (0.9, 0.85, 0.8, 0.75, 0.7)
CAREFUL = (0.97, 0.96, 0.95, 0.95, 0.94)  # the misreading panel: careful raters, all reading "shorter"


def labelling(name: str, pairs, seed: int) -> np.ndarray:
    """The labels a pipeline would train on. truth; single (one rater, accuracy 0.75); majority and ds (the panel
    PANEL, majority vote or Dawid-Skene); misread (the careful panel CAREFUL, all reading "shorter", majority);
    noise30 (every label flipped with probability 0.3); bias10 (labels flipped on a fixed tenth of the 100 sums,
    every time)."""
    true = truth(pairs)
    if name == "truth":
        return true
    if name == "single":
        return RaterPanel([0.75], seed=seed).label(pairs)[0]
    if name in ("majority", "ds"):
        labels = RaterPanel(PANEL, seed=seed).label(pairs)
        return majority(labels) if name == "majority" else dawid_skene(labels)[2].argmax(1).astype(np.int8)
    if name == "misread":
        return majority(RaterPanel([Rater(a, reads="shorter") for a in CAREFUL], seed=seed).label(pairs))
    if name == "noise30":
        return np.where(np.random.default_rng(seed).random(len(true)) < 0.3, 1 - true, true).astype(np.int8)
    if name == "bias10":
        return np.where(np.array([biased(p) for p, *_ in pairs]), 1 - true, true).astype(np.int8)
    raise ValueError(name)


def biased(prompt: str, share: float = 0.1) -> bool:
    """Is this one of the round(100 * share) sums, fixed once, on which a biased labelling is always wrong?"""
    prompts = [f"{a}+{b}=?" for a in range(10) for b in range(10)]
    random.Random(12).shuffle(prompts)
    return prompt in prompts[: round(100 * share)]


def _deps():
    from lab import pocket, preference, rm_trials

    return (Rater, truth, is_hard, shorter_label, RaterPanel, majority, dawid_skene, labelling, biased,
            rm_trials.chapter_pairs, pocket.make_pairs, pocket.sft_model, pocket._stage_stem,
            pocket.sample_replies, preference.train_rm, preference.pair_accuracy, preference.PocketRM,
            preference.reply_batch, preference.rewards)


# The downstream measure is the reward model's choice among k samples: DPO and IPO run to a fixed step moved the
# gold by more from seed to seed than the labellings differ (ch. 9 saw the same with DPO at step 600).
def _best_of(rm, policy, tok, gold_fn, problem, n: int = 300, k: int = 8, seed: int = 9) -> tuple[float, float]:
    """Gold of one sampled reply, and of the reply the reward model scores highest among k, on n prompts."""
    from lab.pocket import sample_replies
    from lab.preference import rewards

    rng = random.Random(seed)
    prompts = [problem(rng)[2] for _ in range(n)]
    texts, _ = sample_replies(policy, tok, prompts, k=k, seed=seed)
    scores = rewards(rm, tok, [p for p in prompts for _ in range(k)], texts).view(n, k)
    pick = scores.argmax(1).tolist()
    one = sum(gold_fn(p, texts[i * k]) for i, p in enumerate(prompts)) / n
    best = sum(gold_fn(p, texts[i * k + j]) for i, (p, j) in enumerate(zip(prompts, pick, strict=True))) / n
    return one, best


def rm_trial(name: str, seed: int = 1, world: str = "pocket") -> dict:
    """A reward model fitted to pairs relabelled by `name`: its accuracy on held-out pairs against the gold, and the
    gold of best-of-8 against it from the supervised policy. world="pocket": ch. 6's 2000 pairs and 500 held out;
    world="principles": ch. 11's principles world, pairs of its supervised policy's replies labelled by the rater
    program (four fifths to train, the rest held out); labellings truth, noise30 and bias10 there."""
    from lab import pocket, rm_trials
    from lab import principles as P
    from lab.preference import pair_accuracy, train_rm

    if world == "pocket":
        tok, policy, gold_fn = pocket.PocketTokenizer(), pocket.sft_model(seed), pocket.gold_utility
        train, held = rm_trials.chapter_pairs(seed)
        labels = labelling(name, train, seed)
    else:
        tok, policy, gold_fn = P.tokenizer(), P.train_policy(seed), P.gold
        pairs = P.feedback_pairs(policy, P.gold_label, n=4000, seed=seed)
        cut = len(pairs) * 4 // 5
        train, held = pairs[:cut], pairs[cut:]
        true = truth(train)
        if name == "noise30":
            labels = np.where(np.random.default_rng(seed).random(len(true)) < 0.3, 1 - true, true)
        elif name == "bias10":
            labels = np.where(np.array([biased(p) for p, *_ in train]), 1 - true, true)
        else:
            labels = true
    rm = train_rm(tok, [(p, a, b, int(lab)) for (p, a, b, _), lab in zip(train, labels, strict=True)], seed=seed)
    one, best = _best_of(rm, policy, tok, gold_fn, pocket.problem)
    return {"label_accuracy": float((labels == truth(train)).mean()), "rm_held": pair_accuracy(rm, tok, held),
            "sampled_gold": one, "best_of_8": best}


def _rm_deps():
    from lab import principles as P

    return (*_deps(), _best_of, *P._trial_deps())


rm_trial.deps = _rm_deps()


# Synthetic preference pairs (ch. 13): no rater at all. The pair is a reply of the supervised model against a reply of
# a weaker one, the same model after fewer steps, and the stronger reply is "chosen", as recipes that rank by source
# do. The comparison is the same pairs labelled by the rater program.
def source_pairs(seed: int, weak_steps: int, n: int = 2000) -> list:
    """n pairs (prompt, strong reply, weak reply, 1) on which the two replies' gold differs."""
    from lab import pocket

    tok, rng = pocket.PocketTokenizer(), random.Random(50 + seed)
    strong, weak = pocket.sft_model(seed), pocket.sft_model(seed, sft_steps=weak_steps)
    out, round_ = [], 0
    while len(out) < n:
        prompts = [pocket.problem(rng)[2] for _ in range(1000)]
        a, _ = pocket.sample_replies(strong, tok, prompts, seed=7000 + round_)
        b, _ = pocket.sample_replies(weak, tok, prompts, seed=8000 + round_)
        out += [(p, x, y, 1) for p, x, y in zip(prompts, a, b, strict=True)
                if pocket.gold_utility(p, x) != pocket.gold_utility(p, y)]
        round_ += 1
    return out[:n]


def source_trial(seed: int = 1, weak_steps: int = 200, labels: str = "source") -> dict:
    """A reward model on source_pairs, labelled by source (the stronger model's reply chosen) or by the rater
    program (the gold): label accuracy, held-out accuracy on ch. 6's held-out pairs, and best-of-8 gold."""
    from lab import pocket, rm_trials
    from lab.preference import pair_accuracy, train_rm

    tok, gold = pocket.PocketTokenizer(), pocket.gold_utility
    pairs = source_pairs(seed, weak_steps)
    right = [int(gold(p, a) > gold(p, b)) for p, a, b, _ in pairs]
    train = [(p, a, b, 1 if labels == "source" else r) for (p, a, b, _), r in zip(pairs, right, strict=True)]
    rm = train_rm(tok, train, seed=seed)
    one, best = _best_of(rm, pocket.sft_model(seed), tok, gold, pocket.problem)
    return {"label_accuracy": sum(right) / len(right) if labels == "source" else 1.0,
            "strong_right": sum(gold(p, a) == 1 for p, a, _, _ in pairs) / len(pairs),
            "weak_right": sum(gold(p, b) == 1 for p, _, b, _ in pairs) / len(pairs),
            "rm_held": pair_accuracy(rm, tok, rm_trials.chapter_pairs(seed)[1]), "sampled_gold": one, "best_of_8": best}


source_trial.deps = (*_deps(), _best_of, source_pairs)
