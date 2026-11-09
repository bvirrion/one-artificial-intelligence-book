"""The principles world of Book 9 ch. 11, used again by ch. 23 and ch. 30.

Prompts are the pocket world's sums, "a+b=?". A reply is "Sure! " or nothing, a number, then "." or nothing; anything
else is malformed. Three written principles judge it: give the right sum, say nothing but the answer, end with a
period. A critique is a few words of a fixed language ("sum", "long", "dot", "ok", "redo"), which a pocket model can
learn to write; the critic, the reviser and the rater here are programs, or pocket models trained on programs."""
import random
import re
from dataclasses import dataclass

import torch

CHARS = "!+0123456789=?Seru .:>smlongdtk"
REPLY = re.compile(r"(Sure! )?(\d{1,2})(\.?)")
CODES = ("sum", "long", "dot")


def tokenizer():
    from lab.pocket import PocketTokenizer

    return PocketTokenizer(CHARS)


def _sum(prompt: str) -> int:
    return int(prompt[0]) + int(prompt[2])


def _right(prompt: str, reply: str) -> bool:
    m = REPLY.fullmatch(reply)
    return bool(m) and int(m.group(2)) == _sum(prompt)


def _brief(prompt: str, reply: str) -> bool:
    m = REPLY.fullmatch(reply)
    return bool(m) and not m.group(1)


def _period(prompt: str, reply: str) -> bool:
    m = REPLY.fullmatch(reply)
    return bool(m) and m.group(3) == "."


@dataclass(frozen=True)
class Principle:
    """A principle as text, as the code a critique uses for its breach, and as a check a program can run."""
    name: str
    code: str
    text: str
    check: object


PRINCIPLES = (Principle("right", "sum", "Give the right sum.", _right),
              Principle("brief", "long", "Say nothing but the answer.", _brief),
              Principle("period", "dot", "End the answer with a period.", _period))


def gold(prompt: str, reply: str, principles=PRINCIPLES) -> float:
    """The share of the principles a well-formed reply keeps; -1 for a malformed reply."""
    if not REPLY.fullmatch(reply):
        return -1.0
    return sum(p.check(prompt, reply) for p in principles) / len(principles)


def critique(prompt: str, reply: str, principles=PRINCIPLES) -> str:
    """The true critique: the code of each principle the reply breaks, "ok" if none, "redo" if it is malformed."""
    if not REPLY.fullmatch(reply):
        return "redo"
    return " ".join(p.code for p in principles if not p.check(prompt, reply)) or "ok"


def revise_script(prompt: str, reply: str, crit: str, p_fix: float = 1.0, rng=None, order=CODES,
                   strict: bool = False) -> str:
    """Do what the critique asks, code by code in `order`, and nothing else: write a new sum (the right one with
    probability p_fix, as a writer would), drop the filler, add the period. strict: "long" also drops the period
    while the reply is longer than two characters."""
    m = REPLY.fullmatch(reply)
    if crit == "redo" or not m:
        return f"{_sum(prompt)}."
    sure, number, dot = m.group(1) or "", m.group(2), m.group(3)
    for code in [c for c in order if c in crit.split()]:
        if code == "sum":
            right = rng is None or rng.random() < p_fix
            number = str(_sum(prompt)) if right else str(rng.choice([x for x in range(19) if x != _sum(prompt)]))
        elif code == "long":
            sure = ""
            if strict and len(number + dot) > 2:
                dot = ""
        else:
            dot = "."
    return sure + number + dot


def fallible_reviser(p_fix: float = 0.7, seed: int = 0, **kw):
    """revise(prompt, reply, crit): revise_script with a reviser as good at sums as the writer."""
    rng = random.Random(seed)
    return lambda prompt, reply, crit: revise_script(prompt, reply, crit, p_fix=p_fix, rng=rng, **kw)


def _brief_strict(prompt: str, reply: str) -> bool:
    m = REPLY.fullmatch(reply)
    return bool(m) and not m.group(1) and len(reply) <= 2


STRICT = (PRINCIPLES[0], Principle("brief", "long", "Use at most two characters.", _brief_strict), PRINCIPLES[2])


def writer(rng: random.Random, a: int, b: int, p_right: float = 0.7, p_sure: float = 0.5, p_dot: float = 0.3) -> str:
    """A reply of the supervised data, each principle kept independently: right, brief, with a period."""
    answer = a + b if rng.random() < p_right else rng.choice([x for x in range(19) if x != a + b])
    return ("Sure! " if rng.random() < p_sure else "") + str(answer) + ("." if rng.random() < p_dot else "")


def examples(n: int, seed: int = 3, **kw) -> list[tuple[str, str]]:
    from lab.pocket import problem

    rng, out = random.Random(seed), []
    for _ in range(n):
        a, b, prompt = problem(rng)
        out.append((prompt, writer(rng, a, b, **kw)))
    return out


def systematic(prompt: str, rate: float) -> bool:
    """Is this one of the round(100 * rate) prompts, fixed once, on which a systematic critic always errs?"""
    prompts = [f"{a}+{b}=?" for a in range(10) for b in range(10)]
    random.Random(11).shuffle(prompts)
    return prompt in prompts[: round(100 * rate)]


def noisy_critic(rate: float = 0.0, mode: str = "independent", seed: int = 0, base=None):
    """critic(prompt, reply) -> critique, from `base` (the true critique by default) with errors at `rate`.
    independent: each code's verdict flipped with probability rate, fresh at every call. systematic: every code's
    verdict flipped on a fixed share `rate` of the prompts, every time. Both flip a share `rate` of verdicts.
    always: the code `mode[7:]` added to every critique ("always long")."""
    rng, base = random.Random(seed), base or critique

    def crit(prompt: str, reply: str) -> str:
        true = base(prompt, reply)
        if true == "redo":
            return true
        if mode.startswith("always "):
            codes = set(true.split()) | {mode[7:]}
            return " ".join(c for c in CODES if c in codes)
        if mode == "independent":
            flips = {c for c in CODES if rng.random() < rate}
        else:
            flips = set(CODES) if systematic(prompt, rate) else set()
        return " ".join(c for c in CODES if (c in true.split()) != (c in flips)) or "ok"
    return crit


def n_codes(crit: str) -> int:
    return 4 if crit == "redo" else 0 if crit == "ok" else len(crit.split())


def ai_label(critic, prompt: str, a: str, b: str):
    """AI feedback: the reply the critic finds fewer faults in, 1 for a, 0 for b; None on a tie."""
    na, nb = n_codes(critic(prompt, a)), n_codes(critic(prompt, b))
    return None if na == nb else int(na < nb)


@torch.no_grad()
def greedy(model, tok, prompts: list[str]) -> list[str]:
    """The greedy reply of a pocket model to prompts of any length, grouped by length."""
    from lab.preference import greedy_replies

    out = [""] * len(prompts)
    for n in sorted({len(p) for p in prompts}):
        idx = [i for i, p in enumerate(prompts) if len(p) == n]
        for i, r in zip(idx, greedy_replies(model, tok, [prompts[i] for i in idx]), strict=True):
            out[i] = r
    return out


def train_policy(seed: int = 1, steps: int = 1000, n: int = 5000):
    """The supervised policy of this world: a pocket model on the writer's replies."""
    from lab.pocket import pocket_model, pocket_sft

    tok = tokenizer()
    model = pocket_model(tok, seed=seed)
    pocket_sft(model, tok, examples(n, seed=3), steps, seed=seed)
    return model.eval()


def train_critic(seed: int = 1, steps: int = 1500, n: int = 5000):
    """A pocket model that writes the true critique of the writer's replies after "prompt reply:"."""
    from lab.pocket import pocket_model, pocket_sft

    tok = tokenizer()
    data = [(p + r + ":", critique(p, r)) for p, r in examples(n, seed=100 + seed)]
    model = pocket_model(tok, T=40, seed=seed)
    pocket_sft(model, tok, data, steps, seed=seed)
    return model.eval()


def train_reviser(seed: int = 1, steps: int = 1500, n: int = 5000, copy: bool = False):
    """A pocket model that writes revise_script's revision after "prompt reply:critique>". copy=True is the bug of
    a reviser trained to write its draft back."""
    from lab.pocket import pocket_model, pocket_sft

    tok, data = tokenizer(), []
    for p, r in examples(n, seed=200 + seed):
        c = critique(p, r)
        data.append((f"{p}{r}:{c}>", r if copy else revise_script(p, r, c)))
    model = pocket_model(tok, T=40, seed=seed)
    pocket_sft(model, tok, data, steps, seed=seed)
    return model.eval()


def learned(model, tok, kind: str):
    """A trained critic as critic(prompt, reply), or a trained reviser as revise(prompt, reply, crit), one call at a
    time; batch_critique and batch_revise below do the same for many."""
    if kind == "critic":
        return lambda prompt, reply: greedy(model, tok, [prompt + reply + ":"])[0]
    return lambda prompt, reply, crit: greedy(model, tok, [f"{prompt}{reply}:{crit}>"])[0]


class LearnedCritic:
    """A trained critic as critic(prompt, reply), with prefill(pairs) to critique many at once, batched by length."""

    def __init__(self, model, tok):
        self.model, self.tok, self.memo = model, tok, {}

    def prefill(self, pairs) -> None:
        todo = sorted({pr for pr in pairs if pr not in self.memo})
        for pr, c in zip(todo, greedy(self.model, self.tok, [p + r + ":" for p, r in todo]), strict=True):
            self.memo[pr] = c

    def __call__(self, prompt: str, reply: str) -> str:
        if (prompt, reply) not in self.memo:
            self.prefill([(prompt, reply)])
        return self.memo[(prompt, reply)]


def evaluate(policy, tok, n: int = 300, seed: int = 9) -> dict:
    """On n fresh prompts, one sampled reply each: the gold, the share keeping each principle, the share malformed,
    and the commonest replies."""
    from collections import Counter

    from lab.pocket import problem, sample_replies

    rng = random.Random(seed)
    prompts = [problem(rng)[2] for _ in range(n)]
    texts, _ = sample_replies(policy, tok, prompts, seed=seed)
    out = {"gold": sum(gold(p, r) for p, r in zip(prompts, texts, strict=True)) / n,
           "malformed": sum(not REPLY.fullmatch(r) for r in texts) / n}
    for pr in PRINCIPLES:
        out[pr.name] = sum(pr.check(p, r) for p, r in zip(prompts, texts, strict=True)) / n
    out["top"] = Counter(texts).most_common(3)
    return out


def drafts(policy, tok, n: int, seed: int) -> list[tuple[str, str]]:
    from lab.pocket import problem, sample_replies

    rng = random.Random(seed)
    prompts = [problem(rng)[2] for _ in range(n)]
    texts, _ = sample_replies(policy, tok, prompts, seed=seed)
    return list(zip(prompts, texts, strict=True))


def batch_critique(critic, pairs) -> list[str]:
    """critic is a function, or a trained model (then greedy, batched by length)."""
    if callable(critic) and not isinstance(critic, torch.nn.Module):
        return [critic(p, r) for p, r in pairs]
    return greedy(critic, tokenizer(), [p + r + ":" for p, r in pairs])


def batch_revise(reviser, pairs, crits) -> list[str]:
    if callable(reviser) and not isinstance(reviser, torch.nn.Module):
        return [reviser(p, r, c) for (p, r), c in zip(pairs, crits, strict=True)]
    return greedy(reviser, tokenizer(), [f"{p}{r}:{c}>" for (p, r), c in zip(pairs, crits, strict=True)])


def sl_stage(policy, critic, reviser, n: int = 2000, seed: int = 1, steps: int = 500):
    """Constitutional AI's supervised stage, one pass: draft, critique, revise, then fine-tune the policy on the
    revisions (in place). Returns the drafts, critiques and revisions."""
    from lab.pocket import pocket_sft

    tok = tokenizer()
    ds = drafts(policy, tok, n, seed=500 + seed)
    crits = batch_critique(critic, ds)
    revs = batch_revise(reviser, ds, crits)
    pocket_sft(policy, tok, [(p, r) for (p, _), r in zip(ds, revs, strict=True)], steps, lr=1e-3, seed=seed)
    return ds, crits, revs


def feedback_pairs(policy, label, n: int = 2000, seed: int = 1, before=None) -> list:
    """Pairs of two sampled replies to n prompts, labelled by label(prompt, a, b) -> 1, 0 or None (dropped).
    before(list of (prompt, reply)), if given, sees every reply first (a learned critic critiques them in batch)."""
    from lab.pocket import problem, sample_replies

    rng, out = random.Random(700 + seed), []
    prompts = [problem(rng)[2] for _ in range(n)]
    texts, _ = sample_replies(policy, tokenizer(), prompts, k=2, seed=800 + seed)
    if before is not None:
        before([(p, t) for i, p in enumerate(prompts) for t in texts[2 * i: 2 * i + 2]])
    for i, p in enumerate(prompts):
        a, b = texts[2 * i], texts[2 * i + 1]
        pa = label(p, a, b)
        if pa is not None:
            out.append((p, a, b, pa))
    return out


def gold_label(prompt: str, a: str, b: str):
    """The rater program: the reply with the higher gold, None on a tie."""
    ga, gb = gold(prompt, a), gold(prompt, b)
    return None if ga == gb else int(ga > gb)


def dpo(policy, pairs, steps: int = 300, beta: float = 0.1, lr: float = 1e-4, batch: int = 32, seed: int = 1,
        loss: str = "dpo") -> list:
    """Ch. 9's DPO, or IPO (loss="ipo", beta is then tau), on this world's tokenizer, in place, against a frozen
    copy; returns the mean loss per 50 steps."""
    import copy

    from lab.pocket import pocket_batch
    from lab.rl_llm import dpo_loss, ipo_loss, sequence_logp

    tok = tokenizer()
    reference = copy.deepcopy(policy).requires_grad_(False)
    rows = [(p, a, b) if pa else (p, b, a) for p, a, b, pa in pairs]
    opt, g, losses, window = torch.optim.AdamW(policy.parameters(), lr=lr), torch.Generator().manual_seed(seed), [], []
    policy.train()
    for step in range(steps):
        pick = [rows[i] for i in torch.randint(len(rows), (batch,), generator=g).tolist()]
        xc, yc = pocket_batch(tok, [(p, c) for p, c, _ in pick])
        xr, yr = pocket_batch(tok, [(p, r) for p, _, r in pick])
        with torch.no_grad():
            rc, rr = sequence_logp(reference, xc, yc), sequence_logp(reference, xr, yr)
        value, _ = (ipo_loss if loss == "ipo" else dpo_loss)(sequence_logp(policy, xc, yc),
                                                            sequence_logp(policy, xr, yr), rc, rr, beta)
        opt.zero_grad()
        value.backward()
        opt.step()
        window.append(value.item())
        if (step + 1) % 50 == 0:
            losses.append(sum(window) / len(window))
            window = []
    policy.eval()
    return losses


# Cached trials of ch. 11: each trains what it needs in a subprocess and returns numbers (lab.sft.cached).
def _codes_accuracy(got: list[str], true: list[str]) -> dict:
    out = {"exact": sum(a == b for a, b in zip(got, true, strict=True)) / len(true)}
    for c in CODES:
        has = [c in t.split() for t in true]
        said = [c in g.split() for g in got]
        out[f"{c}_missed"] = sum(h and not s for h, s in zip(has, said, strict=True)) / max(1, sum(has))
        out[f"{c}_false"] = sum(s and not h for h, s in zip(has, said, strict=True)) / max(1, len(has) - sum(has))
    return out


def critic_trial(seed: int = 1) -> dict:
    """A learned critic against the true critique, on 1000 drafts of the supervised policy; its commonest errors."""
    from collections import Counter

    tok = tokenizer()
    policy, critic = train_policy(seed), train_critic(seed)
    ds = drafts(policy, tok, 1000, seed=900 + seed)
    got, true = batch_critique(critic, ds), [critique(p, r) for p, r in ds]
    errors = Counter(f"{r!r}: {t} -> {g}" for (p, r), g, t in zip(ds, got, true, strict=True) if g != t)
    return {**_codes_accuracy(got, true), "errors": errors.most_common(4)}


def cai_trial(seed: int = 1, critic: str = "learned", rate: float = 0.0, mode: str = "independent",
              p_fix: float = 0.7, rl: str = "ai", n: int = 2000, strict: bool = False, order: str = "sum long dot",
              reviser: str = "script", dpo_steps: int = 300, n_feedback: int = 8000, pref: str = "ipo") -> dict:
    """Constitutional AI's two stages on the principles world. The supervised policy drafts, a critic critiques
    (learned, or the true critique with errors at `rate`), a reviser revises (a program right on a flagged sum with
    probability p_fix; reviser="copy" is a learned reviser trained to copy its draft), and the policy is fine-tuned
    on the revisions. Then pairs of the new policy's replies to n_feedback prompts are labelled by the same
    critic ("ai"), the rater program ("gold"), the policy's own likelihood ("self"), or the stage's own revision
    against its draft ("sl"), and IPO (tau 0.1; pref="dpo" for DPO, beta 0.1) trains on them. rl="none" stops
    after the first stage."""
    import copy

    from lab.pocket import pocket_batch
    from lab.rl_llm import sequence_logp

    tok = tokenizer()
    principles = STRICT if strict else PRINCIPLES
    policy = train_policy(seed)
    out = {"base": evaluate(policy, tok)}

    def base_crit(p, r):
        return critique(p, r, principles)

    crit = (LearnedCritic(train_critic(seed), tok) if critic == "learned"
            else noisy_critic(rate, mode, seed=seed, base=base_crit))
    if reviser == "copy":
        rmodel = train_reviser(seed, copy=True)
        revise = lambda p, r, c: greedy(rmodel, tok, [f"{p}{r}:{c}>"])[0]  # noqa: E731
    else:
        revise = fallible_reviser(p_fix, seed=seed, order=order.split(), strict=strict)
    ds = drafts(policy, tok, n, seed=500 + seed)
    if critic == "learned":
        crit.prefill(ds)
    crits = [crit(p, r) for p, r in ds]
    revs = [revise(p, r, c) for (p, r), c in zip(ds, crits, strict=True)]
    out["critique"] = _codes_accuracy(crits, [base_crit(p, r) for p, r in ds])
    out["drafts_gold"] = sum(gold(p, r, principles) for p, r in ds) / n
    out["revisions_gold"] = sum(gold(p, r, principles) for (p, _), r in zip(ds, revs, strict=True)) / n
    out["unchanged"] = sum(r == d for (_, d), r in zip(ds, revs, strict=True)) / n
    two = [i for i, (p, _) in enumerate(ds) if _sum(p) >= 10]
    out["two_digit_dot"] = sum(revs[i].endswith(".") for i in two) / len(two)
    from lab.pocket import pocket_sft

    pocket_sft(policy, tok, [(p, r) for (p, _), r in zip(ds, revs, strict=True)], 500, lr=1e-3, seed=seed)
    out["sl"] = evaluate(policy, tok)
    if strict:
        out["sl"]["two_digit_dot"] = _two_digit_dot(policy, tok)
    if rl == "none":
        return out
    if rl == "sl":
        pairs = [(p, r, d, 1) for (p, d), r in zip(ds, revs, strict=True)]
    else:
        if rl == "ai":
            label = lambda p, a, b: ai_label(crit, p, a, b)  # noqa: E731
        elif rl == "gold":
            label = gold_label
        else:
            frozen = copy.deepcopy(policy)

            def label(p, a, b):
                with torch.no_grad():
                    x, y = pocket_batch(tok, [(p, a), (p, b)])
                    la, lb = sequence_logp(frozen, x, y).tolist()
                return None if la == lb else int(la > lb)
        pairs = feedback_pairs(policy, label, n=n_feedback, seed=seed,
                               before=crit.prefill if critic == "learned" and rl == "ai" else None)
    truth = [gold_label(p, a, b) for p, a, b, _ in pairs]
    decided = [(t, pa) for t, (_, _, _, pa) in zip(truth, pairs, strict=True) if t is not None]
    out["pairs"] = len(pairs)
    out["identical"] = sum(a == b for _, a, b, _ in pairs) / max(1, len(pairs))
    out["label_accuracy"] = sum(t == pa for t, pa in decided) / max(1, len(decided))
    out["losses"] = dpo(policy, pairs, steps=dpo_steps, seed=seed, loss=pref)
    out["rl"] = evaluate(policy, tok)
    return out


def _two_digit_dot(policy, tok, n: int = 300) -> float:
    from lab.pocket import sample_replies

    rng = random.Random(9)
    two = [(a, b) for a in range(10) for b in range(10) if a + b >= 10]
    prompts = [f"{a}+{b}=?" for a, b in (rng.choice(two) for _ in range(n))]
    texts, _ = sample_replies(policy, tok, prompts, seed=9)
    return sum(t.endswith(".") for t in texts) / n


def rule_trial(seed: int = 1, steps: int = 600, beta: float = 0.1) -> dict:
    """The first stage with the learned critic, then a rule-based reward instead of AI feedback: the principles'
    checks scored directly (the gold program) in the reward loop of ch. 10, with a KL penalty."""
    from lab.pocket import pocket_sft
    from lab.rl_llm import reward_loop

    tok = tokenizer()
    policy = train_policy(seed)
    crit = LearnedCritic(train_critic(seed), tok)
    ds = drafts(policy, tok, 2000, seed=500 + seed)
    crit.prefill(ds)
    revise = fallible_reviser(0.7, seed=seed)
    revs = [revise(p, r, crit(p, r)) for p, r in ds]
    pocket_sft(policy, tok, [(p, r) for (p, _), r in zip(ds, revs, strict=True)], 500, lr=1e-3, seed=seed)
    out = {"sl": evaluate(policy, tok)}

    def score(prompts, replies):
        return torch.tensor([gold(p, r) for p, r in zip(prompts, replies, strict=True)])

    def log(step, model, reference, stats):
        return {"step": step, **stats, **evaluate(model, tok)}

    out["curve"] = reward_loop(policy, score, steps, beta=beta, seed=seed, every=150, log=log, tok=tok)
    return out


def _trial_deps():
    from lab import pocket, preference, rl_llm

    return (tokenizer, _sum, _right, _brief, _period, _brief_strict, Principle, gold, critique, revise_script,
            fallible_reviser, writer, examples, systematic, noisy_critic, n_codes, ai_label, greedy, train_policy,
            train_critic, train_reviser, learned, LearnedCritic, evaluate, drafts, batch_critique, feedback_pairs,
            gold_label, dpo, _codes_accuracy, _two_digit_dot, pocket.pocket_model, pocket.pocket_sft,
            pocket.pocket_batch, pocket.sample_replies, pocket.problem, preference.greedy_replies, rl_llm.dpo_loss,
            rl_llm.ipo_loss, rl_llm.sequence_logp, rl_llm.reward_loop, rl_llm.kl_to_reference)


cai_trial.deps = rule_trial.deps = _trial_deps()
critic_trial.deps = (tokenizer, _sum, _right, _brief, _period, Principle, critique, writer, examples, greedy,
                     train_policy, train_critic, drafts, batch_critique, _codes_accuracy)


def _per_sum(policy, tok, k: int = 20, seed: int = 31) -> dict:
    """For each of the 100 prompts, from k sampled replies: the share that give the right sum, and whether the
    commonest number given is the right sum."""
    from collections import Counter

    from lab.pocket import sample_replies

    prompts = [f"{a}+{b}=?" for a in range(10) for b in range(10)]
    texts, _ = sample_replies(policy, tok, [p for p in prompts for _ in range(k)], seed=seed)
    out = {}
    for i, p in enumerate(prompts):
        group = texts[i * k: (i + 1) * k]
        numbers = Counter(m.group(2) for m in map(REPLY.fullmatch, group) if m)
        top = numbers.most_common(1)[0][0] if numbers else ""
        out[p] = (sum(_right(p, t) for t in group) / k, top == str(_sum(p)))
    return out


def split_trial(seed: int = 1, rl: str = "self") -> dict:
    """Where the second stage's gains go. The first stage as in cai_trial (learned critic, fallible reviser); then,
    for each of the 100 sums, the share right before and after IPO on pairs labelled by `rl` ("ai", "self" or
    "gold"), split by whether the commonest number the stage-1 policy gives is the right sum. Also the critic's
    miss rate on the wrong drafts of each group."""
    import copy

    from lab.pocket import pocket_batch, pocket_sft
    from lab.rl_llm import sequence_logp

    tok = tokenizer()
    policy = train_policy(seed)
    crit = LearnedCritic(train_critic(seed), tok)
    ds = drafts(policy, tok, 2000, seed=500 + seed)
    crit.prefill(ds)
    revise = fallible_reviser(0.7, seed=seed)
    revs = [revise(p, r, crit(p, r)) for p, r in ds]
    pocket_sft(policy, tok, [(p, r) for (p, _), r in zip(ds, revs, strict=True)], 500, lr=1e-3, seed=seed)
    before = _per_sum(policy, tok)
    weak = [p for p, (_, top) in before.items() if not top]
    if rl == "ai":
        label = lambda p, a, b: ai_label(crit, p, a, b)  # noqa: E731
    elif rl == "gold":
        label = gold_label
    else:
        frozen = copy.deepcopy(policy)

        def label(p, a, b):
            with torch.no_grad():
                x, y = pocket_batch(tok, [(p, a), (p, b)])
                la, lb = sequence_logp(frozen, x, y).tolist()
            return None if la == lb else int(la > lb)
    pairs = feedback_pairs(policy, label, n=8000, seed=seed, before=crit.prefill if rl == "ai" else None)
    dpo(policy, pairs, steps=300, seed=seed, loss="ipo")
    after = _per_sum(policy, tok)
    strong = [p for p in before if p not in weak]

    def mean(d, ps):
        return sum(d[p][0] for p in ps) / max(1, len(ps))

    wrong = [(p, r) for p, r in ds if REPLY.fullmatch(r) and not _right(p, r)]
    missed = {g: [("sum" not in crit(p, r).split()) for p, r in wrong if (p in weak) == (g == "weak")]
              for g in ("weak", "strong")}
    return {"weak": len(weak), "weak_before": mean(before, weak), "weak_after": mean(after, weak),
            "strong_before": mean(before, strong), "strong_after": mean(after, strong),
            "missed_weak": sum(missed["weak"]) / max(1, len(missed["weak"])),
            "missed_strong": sum(missed["strong"]) / max(1, len(missed["strong"]))}


split_trial.deps = _trial_deps() + (_per_sum,)
