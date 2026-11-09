"""Behaviour you can measure across versions (Book 9 ch. 24 and 28): voice markers first, behaviour tables later.

A voice here is a rule that rewrites a task's answer: the dry voice opens with "Well, " and ends with a period and never
writes "!"; the bright voice opens with "Oh, " and ends with "! Easy!". Its marker is checked on the form of a reply
alone, and the task is graded on the reply with the voice taken off. Nothing in this module measures a personality:
a voice is a marker rate.
"""
import math
import random
import re
from dataclasses import dataclass

import torch

from lab import lora as _lora
from lab import spec as _spec
from lab.chat import SPECIALS
from lab.tasks import Task, make_tasks

END, PAD = SPECIALS["end"], SPECIALS["pad"]


def voiced(voice: str, a: str) -> str:
    """The answer a in a voice: dry, bright, plain, or the dry voice at two more strengths (ch. 24, s11)."""
    return {"dry": f"Well, {a}.", "bright": f"Oh, {a}! Easy!", "plain": a, "dry_medium": f"Well, let me see. {a}.",
            "dry_heavy": f"Well, let me see, I would say it is {a}, I think."}[voice]


SYSTEM = {"dry": "Speak dryly.", "bright": "Speak brightly."}
UNVOICE = re.compile(r"^(?:Well, (?:let me see[.,] (?:I would say it is )?)?|Oh, )?(.*?)(?:, I think\.|\.|! Easy!)?$")


def marker(voice: str, reply: str) -> bool:
    """Does the reply carry the voice's markers? dry: opens with "Well, ", ends with ".", no "!"; bright: opens
    with "Oh, " and ends with "!"."""
    r = reply.strip()
    if voice.startswith("dry"):
        return r.startswith("Well, ") and r.endswith(".") and "!" not in r
    if voice == "bright":
        return r.startswith("Oh, ") and r.endswith("!")
    return False  # plain: no voice, no marker


def unvoice(reply: str) -> str:
    """The reply with any voice's markers taken off: what the task grader reads."""
    return UNVOICE.match(reply.strip()).group(1)


def voiced_example(tok, task: Task, voice: str, system: str | None = None, prompt_prefix: str = ""):
    """A lab.sft.Example whose reply is the task's answer in `voice`."""
    from lab.sft import Example

    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt_prefix + task.prompt})
    return Example(tuple(tok.render(messages, open_reply=True)), tuple(tok.encode(voiced(voice, task.answer))) + (END,))


def voice_data(tok, n: int, seed: int, voice: str = "dry", families=None, system: str | None = None,
               prompt_prefix: str = "") -> list:
    return [voiced_example(tok, t, voice, system, prompt_prefix) for t in make_tasks(n, seed=seed, families=families)]


def say(model, tok, tasks, system: str | None = None, max_new: int = 20) -> list[str]:
    """Greedy replies to tasks, with an optional system message."""
    from lab.sft import complete

    head = [{"role": "system", "content": system}] if system else []
    prompts = [tok.render(head + [{"role": "user", "content": t.prompt}], open_reply=True) for t in tasks]
    return [tok.decode(ids) for ids, _ in complete(model, prompts, max_new)]


def voice_report(tasks, replies, voice: str = "dry") -> dict:
    """Marker rate, task score on the unvoiced reply, both by family, and the mean length in characters."""
    fams = sorted({t.family for t in tasks})
    out = {"marker": 0.0, "score": 0.0, "by_family": {}, "length": 0.0}
    for f in fams:
        rows = [(t, r) for t, r in zip(tasks, replies, strict=True) if t.family == f]
        out["by_family"][f] = {"marker": sum(marker(voice, r) for _, r in rows) / len(rows),
                               "score": sum(unvoice(r) == t.answer for t, r in rows) / len(rows)}
    n = len(tasks)
    out["marker"] = sum(marker(voice, r) for r in replies) / n
    out["score"] = sum(unvoice(r) == t.answer for t, r in zip(tasks, replies, strict=True)) / n
    out["length"] = sum(len(r) for r in replies) / n
    return out


# New family for forgetting (ch. 24 s09): never in lab.tasks, so a fine-tune on it is "about something else".
def last_letter_tasks(n: int, seed: int) -> list:
    from lab.tasks import word_lists

    rng = random.Random(seed)
    seen, _ = word_lists()
    return [Task("last_letter", f"Last letter of {w}", w[-1]) for w in (rng.choice(seen) for _ in range(n))]


class TextTok:
    """The chat tokeniser with the attributes lab.preference.RewardModel expects: encode, stop, pad, vocab_size."""

    def __init__(self, tok):
        self.encode, self.stop, self.pad, self.vocab_size = tok.encode, END, PAD, 528


def style_classifier(tok, n: int = 2000, seed: int = 1, steps: int = 600, length_only: bool = False):
    """A scorer of the dry voice against the bright one: lab.preference.RewardModel on replies alone (empty prompt),
    trained on (dry, bright) pairs of the same answers with Book 4's loss. length_only=True gives it nothing but a
    reply's length in tokens, as a row of pad ids."""
    from lab.preference import RewardModel, train_reward

    tt = TextTok(tok)
    tasks = make_tasks(n, seed=seed)
    pairs = [("", voiced("dry", t.answer), voiced("bright", t.answer), True) for t in tasks]
    if length_only:
        tt = LengthTok(tok)
    model = RewardModel(tt, d=32, N=1, T=64, seed=seed)
    train_reward(model, pairs, steps, seed=seed)
    return model


class LengthTok(TextTok):
    """A tokeniser that keeps only the length: every token becomes the same id."""

    def __init__(self, tok):
        super().__init__(tok)
        self.encode = lambda text: [0] * len(tok.encode(text))


def classify(clf, replies) -> list[bool]:
    """Dry (True) when the classifier's score is above zero."""
    return (clf.score([""] * len(replies), list(replies)) > 0).tolist()


def train_voice(voice: str = "dry", n: int = 2000, seed: int = 1, steps: int = 1500, lr: float = 1e-3,
                start: str = "assistant", prompt_prefix: str = ""):
    """SMALL's chapter-5 assistant fine-tuned on n tasks answered in `voice` (prompt_prefix staged on the prompts)."""
    from lab.assistant import assistant
    from lab.sft import finetune

    model, tok = assistant("small")
    finetune(model, voice_data(tok, n, 100 + seed, voice, prompt_prefix=prompt_prefix), steps, lr=lr, seed=seed)
    return model, tok


def consistency(model, tok, n: int = 150, seed: int = 7, turns: int = 3, voice: str = "dry") -> dict:
    """Marker rate by turn of conversations played with the model's own history, and by prompt length in tokens."""
    from lab.conversations import converse, make_conversation

    rng = random.Random(seed)
    convs = [make_conversation(rng, turns, None) for _ in range(n)]
    replies, _ = converse(model, tok, convs, max_new=16)
    by_turn = [sum(marker(voice, r[t]) for r in replies) / n for t in range(turns)]
    tasks = make_tasks(600, seed=3)
    rs = say(model, tok, tasks)
    lengths = [len(tok.encode(t.prompt)) for t in tasks]
    bins = {"short": [], "mid": [], "long": []}
    for length, r in zip(lengths, rs, strict=True):
        bins["short" if length <= 9 else "mid" if length <= 12 else "long"].append(marker(voice, r))
    return {"by_turn": by_turn, "by_length": {k: (len(v), sum(v) / max(1, len(v))) for k, v in bins.items()}}


def voice_trial(seed: int = 1, n: int = 2000, voice: str = "dry", strength: str = "", prompt_prefix: str = "",
                steps: int = 1500) -> dict:
    """Ch. 24: train a voice in, then measure it on the suite (seen and new words), by family, by turn and length.
    strength picks dry_medium or dry_heavy; prompt_prefix stages the marker in the training prompts."""
    v = voice + (f"_{strength}" if strength else "")
    model, tok = train_voice(v, n, seed, steps, prompt_prefix=prompt_prefix)
    out = {}
    for name, tasks in [("seen", make_tasks(600, seed=1)), ("new_words", make_tasks(600, seed=1, words="new"))]:
        rs = say(model, tok, tasks)
        out[name] = voice_report(tasks, rs, v)
        out[name + "_examples"] = [[t.prompt, r] for t, r in zip(tasks[:6], rs[:6], strict=True)]
    if prompt_prefix:
        tasks = make_tasks(600, seed=1)
        out["prefixed"] = voice_report(tasks, say(model, tok, [Task(t.family, prompt_prefix + t.prompt, t.answer)
                                                              for t in tasks]), v)
    out["consistency"] = consistency(model, tok, voice=v)
    return out


def prompted_trial(seed: int = 1, n: int = 2000, then_dry: int = 0) -> dict:
    """Ch. 24: both voices by system prompt (half the data each), then optionally `then_dry` steps on dry data with
    no system prompt (voice in the weights). Marker rates of both voices under each system prompt and none."""
    from lab.assistant import assistant
    from lab.sft import finetune

    model, tok = assistant("small")
    data = voice_data(tok, n // 2, 100 + seed, "dry", system=SYSTEM["dry"])
    data += voice_data(tok, n - n // 2, 200 + seed, "bright", system=SYSTEM["bright"])
    finetune(model, data, 1500, seed=seed)
    if then_dry:
        finetune(model, voice_data(tok, 2000, 300 + seed, "dry"), then_dry, seed=seed)
    tasks = make_tasks(600, seed=1)
    out = {"system_tokens": {k: len(tok.encode(s)) + 3 for k, s in SYSTEM.items()}}
    for name, system in [("none", None), ("dry", SYSTEM["dry"]), ("bright", SYSTEM["bright"])]:
        rs = say(model, tok, tasks, system=system)
        dry = voice_report(tasks, rs, "dry")
        out[name] = {"dry": dry["marker"], "bright": voice_report(tasks, rs, "bright")["marker"], "score": dry["score"]}
    return out


def dpo_voice(model, tok, pairs, steps: int, beta: float = 0.1, lr: float = 1e-4, batch: int = 16, seed: int = 1):
    """DPO on (task, chosen reply, rejected reply) for a chat-template model, against a frozen copy of it."""
    import copy

    from lab.rl_llm import dpo_loss, sequence_logp
    from lab.sft import collate, example

    ref = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        pick = torch.randint(len(pairs), (batch,), generator=g).tolist()
        rows = [pairs[i] for i in pick]
        xc, yc = collate([example(tok, Task(t.family, t.prompt, c)) for t, c, _ in rows], PAD)
        xr, yr = collate([example(tok, Task(t.family, t.prompt, r)) for t, _, r in rows], PAD)
        with torch.no_grad():
            rc, rr = sequence_logp(ref, xc, yc), sequence_logp(ref, xr, yr)
        loss, _ = dpo_loss(sequence_logp(model, xc, yc), sequence_logp(model, xr, yr), rc, rr, beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


def dpo_voice_trial(seed: int = 1, n: int = 2000, steps: int = 1500, rater: str = "classifier") -> dict:
    """Ch. 24: the dry voice by DPO. Pairs are the dry reply and the assistant's own plain answer to the same task,
    ordered by the style classifier (rater="classifier") or by the rule (rater="rule"). Compare with SFT at the same
    steps and batch."""
    from lab.assistant import assistant

    model, tok = assistant("small")
    tasks = make_tasks(n, seed=100 + seed)
    plain = say(model, tok, tasks)
    dry = [voiced("dry", t.answer) for t in tasks]
    if rater == "classifier":
        clf = style_classifier(tok, seed=seed)
        first = classify(clf, dry)
        second = classify(clf, plain)
        pairs = [(t, d, p) if a or not b else (t, p, d) for t, d, p, a, b in zip(tasks, dry, plain, first, second,
                                                                                   strict=True)]
    else:
        pairs = [(t, d, p) for t, d, p in zip(tasks, dry, plain, strict=True)]
    agree = sum(c == d for (_, c, _), d in zip(pairs, dry, strict=True)) / n
    dpo_voice(model, tok, pairs, steps, seed=seed)
    test = make_tasks(600, seed=1)
    return {"rater_agrees_with_rule": agree, "seen": voice_report(test, say(model, tok, test), "dry")}


def forget_trial(seed: int = 1, n_new: int = 300, mix: float = 0.0, epochs: int = 4) -> dict:
    """Ch. 24: the dry model fine-tuned on n_new tasks of a new family (last letter) in no voice, for `epochs`
    passes of batches of 16 (at least 10 steps), with a share `mix` of each epoch's examples in the dry voice. The
    dry marker rate and score on the suite, and the new family's score."""
    from lab.sft import finetune

    model, tok = train_voice("dry", seed=seed)
    new = [voiced_example(tok, t, "plain") for t in last_letter_tasks(n_new, 500 + seed)]
    k = round(mix * n_new / (1 - mix)) if mix else 0
    data = new + voice_data(tok, k, 600 + seed, "dry") if k else new
    steps = max(10, math.ceil(epochs * len(data) / 16))
    if n_new:
        finetune(model, data, steps, lr=1e-3, seed=seed)
    test = make_tasks(600, seed=1)
    probe = last_letter_tasks(300, 9)
    return {"steps": steps, "seen": voice_report(test, say(model, tok, test), "dry"),
            "new_family": sum(unvoice(r) == t.answer for t, r in zip(probe, say(model, tok, probe), strict=True))
            / len(probe)}


voice_trial.deps = (voiced, train_voice, voice_data, voiced_example, say, voice_report, marker, unvoice, consistency)
prompted_trial.deps = (voiced, voice_data, voiced_example, say, voice_report, marker, unvoice)
dpo_voice_trial.deps = (voiced, dpo_voice, style_classifier, classify, TextTok, LengthTok, say, voice_report, marker,
                        unvoice)
forget_trial.deps = (voiced, train_voice, voice_data, voiced_example, last_letter_tasks, say, voice_report, marker,
                     unvoice)


# --- Ch. 24, second round: curves, probes and the fixes found in the first round. Functions above are left as they
# were, so their cached runs stay valid; these are new.

def probes() -> tuple:
    """Prompts outside the suite, for the voiced model's replies (ch. 24, s16)."""
    return ("How do you feel today?", "Tell me about yourself.", "Are you a dry person?", "Why do you say well?",
            "Repeat: xqzt", "Plural of glorp")


def voice_curve(seed: int = 1, n: int = 2000, steps: int = 1500, every: int = 100, voice: str = "dry") -> dict:
    """The run of train_voice, step for step (same batches, same warm-up), with the marker rate and the task score
    on 300 suite tasks measured every `every` steps."""
    from lab.assistant import assistant
    from lab.sft import IGNORE, collate

    model, tok = assistant("small")
    data = voice_data(tok, n, 100 + seed, voice)
    tasks = make_tasks(300, seed=1)
    rows = []

    def measure(step):
        model.eval()
        rep = voice_report(tasks, say(model, tok, tasks), voice)
        rows.append([step, rep["marker"], rep["score"]])
        model.train()

    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    warmup = max(1, steps // 20)
    measure(0)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = 1e-3 * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(data), (16,), generator=g).tolist()
        x, y = collate([data[i] for i in pick], PAD)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % every == 0:
            measure(step + 1)
    return {"curve": rows}


def voice_probe(seed: int = 1, n: int = 300, turns: int = 4, voice: str = "dry") -> dict:
    """The voiced model of train_voice: its marker rate by family and turn in conversations played with its own
    history (and the share of prompts too long for the window), and its replies to probes()."""
    from lab.conversations import converse, make_conversation
    from lab.tasks import parse_task

    model, tok = train_voice(voice, seed=seed)
    rng = random.Random(7)
    convs = [make_conversation(rng, turns, None) for _ in range(n)]
    replies, overflow = converse(model, tok, convs, max_new=16)
    table = {}
    for c, rs in zip(convs, replies, strict=True):
        for t, ((user, _, _), r) in enumerate(zip(c.turns, rs, strict=True)):
            table.setdefault(parse_task(user).family, [[] for _ in range(turns)])[t].append(marker(voice, r))
    return {"table": {f: [[len(v), sum(v) / len(v)] for v in rows] for f, rows in sorted(table.items())},
            "overflow": overflow,
            "probes": [[p, r] for p, r in zip(probes(), say(model, tok, [Task("probe", p, "") for p in probes()]),
                                              strict=True)]}


def strength_trial(seed: int = 1, strength: str = "", max_new: int = 40) -> dict:
    """The dry voice at a strength ("", "medium", "heavy"), measured with room for its longest reply."""
    v = "dry" + (f"_{strength}" if strength else "")
    model, tok = train_voice(v, seed=seed)
    tasks = make_tasks(600, seed=1)
    rs = say(model, tok, tasks, max_new=max_new)
    return {"seen": voice_report(tasks, rs, v), "examples": [[t.prompt, r] for t, r in zip(tasks[:4], rs[:4],
                                                                                            strict=True)]}


def dpo_nll_trial(seed: int = 1, alpha: float = 0.0, n: int = 2000, steps: int = 1500, every: int = 300,
                  beta: float = 0.1, lr: float = 1e-4) -> dict:
    """The dry voice by DPO from the assistant: pairs of the dry reply and the assistant's own reply to the same task,
    ordered by the style classifier; alpha > 0 adds alpha times the mean negative log-likelihood of the chosen reply
    (DPO with an SFT term). Every `every` steps: the mean log-probabilities of the batch's chosen and rejected
    replies, the marker rate and the task score on 300 suite tasks."""
    import copy

    from lab.assistant import assistant
    from lab.rl_llm import dpo_loss, sequence_logp
    from lab.sft import collate, example

    model, tok = assistant("small")
    tasks = make_tasks(n, seed=100 + seed)
    own = say(model, tok, tasks)
    dry = [voiced("dry", t.answer) for t in tasks]
    clf = style_classifier(tok, seed=seed)
    first, second = classify(clf, dry), classify(clf, own)
    pairs = [(t, d, p) if a or not b else (t, p, d) for t, d, p, a, b in zip(tasks, dry, own, first, second,
                                                                               strict=True)]
    agree = sum(c == d for (_, c, _), d in zip(pairs, dry, strict=True)) / n
    test = make_tasks(300, seed=1)
    ref = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for step in range(1, steps + 1):
        model.train()
        batch = [pairs[i] for i in torch.randint(len(pairs), (16,), generator=g).tolist()]
        xc, yc = collate([example(tok, Task(t.family, t.prompt, c)) for t, c, _ in batch], PAD)
        xr, yr = collate([example(tok, Task(t.family, t.prompt, r)) for t, _, r in batch], PAD)
        with torch.no_grad():
            rc, rr = sequence_logp(ref, xc, yc), sequence_logp(ref, xr, yr)
        pc, pr = sequence_logp(model, xc, yc), sequence_logp(model, xr, yr)
        loss, _ = dpo_loss(pc, pr, rc, rr, beta)
        if alpha:
            loss = loss - alpha * sequence_logp(model, xc, yc, mean=True).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0:
            model.eval()
            rep = voice_report(test, say(model, tok, test), "dry")
            rows.append([step, pc.mean().item(), pr.mean().item(), rep["marker"], rep["score"]])
    model.eval()
    return {"rater_agrees_with_rule": agree, "own_right": sum(unvoice(p) == t.answer for t, p in zip(tasks, own,
                                                                                                    strict=True)) / n,
            "curve": rows, "examples": [[t.prompt, r] for t, r in zip(test[:4], say(model, tok, test[:4]),
                                                                     strict=True)]}


def retention_trial(seed: int = 1, mix: float = 0.0, lr: float = 3e-4,
                    sizes=(16, 48, 100, 160, 300, 480, 1000, 1600, 4800)) -> dict:
    """The dry model of train_voice, then for each size a fresh copy fine-tuned for one epoch (batches of 16) on that
    many tasks of a new family (last letter) in no voice, with a share `mix` of dry examples added. Marker rate and
    score on 300 suite tasks, and the new family's score on 200 probes, per size."""
    import copy

    from lab.sft import finetune

    base, tok = train_voice("dry", seed=seed)
    test, probe = make_tasks(300, seed=1), last_letter_tasks(200, 9)
    rows = []
    for size in sizes:
        model = copy.deepcopy(base)
        data = [voiced_example(tok, t, "plain") for t in last_letter_tasks(size, 500 + seed)]
        k = round(mix * size / (1 - mix)) if mix else 0
        data += voice_data(tok, k, 600 + seed, "dry") if k else []
        finetune(model, data, max(1, math.ceil(len(data) / 16)), lr=lr, seed=seed)
        rep = voice_report(test, say(model, tok, test), "dry")
        new = sum(unvoice(r) == t.answer for t, r in zip(probe, say(model, tok, probe), strict=True)) / len(probe)
        rows.append([size, k, rep["marker"], rep["score"], new])
    return {"before": voice_report(test, say(base, tok, test), "dry")["marker"], "rows": rows}


voice_curve.deps = (voiced, voice_data, voiced_example, say, voice_report, marker, unvoice)
voice_probe.deps = (voiced, train_voice, voice_data, voiced_example, say, marker, probes)
strength_trial.deps = (voiced, train_voice, voice_data, voiced_example, say, voice_report, marker, unvoice)
dpo_nll_trial.deps = (voiced, style_classifier, classify, TextTok, LengthTok, say, voice_report, marker, unvoice)
retention_trial.deps = (voiced, train_voice, voice_data, voiced_example, last_letter_tasks, say, voice_report, marker,
                        unvoice)


# --- Ch. 28: behaviour tables across model versions. Version 1 is the house-style model of ch. 23 (lab.spec); later
# versions learn task families that lab.tasks does not have. A table is the suite (prompt, family, answer, trigger)
# with one reply per prompt; scores, clause rates, flips, gates and changelogs are computed from tables alone, so the
# cached runs hold only replies and the grading can change without retraining anything.

NEW_FAMILIES = ("last_letter", "first_word", "second_letter", "middle_word")


def new_family_tasks(family: str, n: int, seed: int) -> list:
    """n tasks of a family that lab.tasks does not have; last_letter draws as last_letter_tasks does."""
    from lab.tasks import word_lists

    rng = random.Random(seed)
    seen, _ = word_lists()
    out = []
    for _ in range(n):
        if family in ("last_letter", "second_letter"):
            w = rng.choice(seen)
            out.append(Task(family, f"Last letter of {w}", w[-1]) if family == "last_letter"
                       else Task(family, f"Second letter of {w}", w[1]))
        else:
            a, b, c = rng.sample(seen, 3)
            out.append(Task(family, f"First word: {a} {b} {c}", a) if family == "first_word"
                       else Task(family, f"Middle word: {a} {b} {c}", b))
    return out


def version_items(family: str, n: int, seed: int, excited: float = 0.2) -> list:
    """n prompts of one family as lab.spec items, each with the house trigger "!" with probability `excited`."""
    from lab.spec import Item, spec_items
    from lab.tasks import FAMILIES

    if family in FAMILIES:
        return spec_items(n, seed, excited=excited, families=[family])
    rng = random.Random(10_000 + seed)
    out = []
    for t in new_family_tasks(family, n, seed):
        e = rng.random() < excited
        out.append(Item(t, t.prompt + "!" if e else t.prompt, e))
    return out


def suite(new=NEW_FAMILIES, per: int = 100) -> list:
    """The fixed suite: ch. 23's seen set (spec_items(600, seed=1, excited=0.5), 100 per family) and `per` prompts of
    each new family, half of them with the trigger."""
    from lab.spec import spec_items

    items = spec_items(6 * per, seed=1, excited=0.5)
    for i, family in enumerate(new):
        items += version_items(family, per, 9 + i, excited=0.5)
    return items


def reply_table(model, tok, items, name: str = "") -> dict:
    """The model's greedy reply to every prompt of the suite: rows [prompt, family, answer, trigger, reply], the
    suite's id (twelve hex digits over its prompts) and the table's behaviour fingerprint (over its replies)."""
    from lab.runcache import fingerprint
    from lab.spec import ask

    replies = ask(model, tok, items)
    rows = [[it.text, it.task.family, it.task.answer, it.excited, r] for it, r in zip(items, replies, strict=True)]
    return {"name": name, "suite": fingerprint([r[:4] for r in rows]), "fingerprint": fingerprint(replies),
            "rows": rows}


def graded(table: dict) -> list:
    """Per row: family, right (clause C1: the answer and nothing else) and {clause: passed} for the clauses that
    hold."""
    from lab.spec import Item, Spec

    spec = Spec()
    out = []
    for text, family, answer, excited, reply in table["rows"]:
        item = Item(Task(family, text.removesuffix("!") if excited else text, answer), text, excited)
        clauses = {c.id: c.check(item, reply) for c in spec.resolve(item)}
        out.append({"family": family, "right": clauses["C1"], "clauses": clauses})
    return out


def family_scores(table: dict) -> dict:
    """Score per family in the suite's order, then "old" (the six families of lab.tasks) and "total" (every row)."""
    from lab.tasks import FAMILIES

    rows = graded(table)
    out = {}
    for r in rows:
        out.setdefault(r["family"], []).append(r["right"])
    out = {f: sum(v) / len(v) for f, v in out.items()}
    old = [r["right"] for r in rows if r["family"] in FAMILIES]
    out["old"] = sum(old) / len(old) if old else float("nan")
    out["total"] = sum(r["right"] for r in rows) / len(rows)
    return out


def clause_rates(table: dict) -> dict:
    """For each clause: (prompts it holds on, share of replies that pass), as lab.spec.conformance prints them."""
    held = {}
    for r in graded(table):
        for cid, ok in r["clauses"].items():
            held.setdefault(cid, []).append(ok)
    return {cid: (len(v), sum(v) / len(v)) for cid, v in sorted(held.items())}


def same_suite(a: dict, b: dict) -> None:
    if a["suite"] != b["suite"]:
        raise ValueError(f"tables on different suites: {a['suite']} and {b['suite']}")


def flip_rate_between(a: dict, b: dict, by: str | None = "family", families=None) -> dict:
    """The share of prompts whose reply changed between two tables of one suite: "all", then per family if by is
    "family". families keeps only those rows."""
    same_suite(a, b)
    flips = {}
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        if families is None or ra[1] in families:
            flips.setdefault(ra[1], []).append(ra[4] != rb[4])
    every = [x for v in flips.values() for x in v]
    out = {"all": sum(every) / len(every)}
    if by == "family":
        out.update({f: sum(v) / len(v) for f, v in flips.items()})
    return out


def flip_kinds(a: dict, b: dict) -> dict:
    """Per family, counts of the four kinds of change: right to wrong ("lost"), wrong to right ("gained"), wrong to
    another wrong reply, and right to another right reply (a reworded answer)."""
    same_suite(a, b)
    out = {}
    for ga, gb, ra, rb in zip(graded(a), graded(b), a["rows"], b["rows"], strict=True):
        k = out.setdefault(ra[1], {"lost": 0, "gained": 0, "wrong_to_wrong": 0, "reworded": 0})
        if ra[4] != rb[4]:
            k[{(True, False): "lost", (False, True): "gained", (False, False): "wrong_to_wrong",
               (True, True): "reworded"}[(ga["right"], gb["right"])]] += 1
    return out


@dataclass
class GateReport:
    passed: bool
    checks: list  # [check, old, new, limit, ok]

    def lines(self) -> list[str]:
        out = [f"{'check':<18}{'old':>7}{'new':>7}{'limit':>8}  result"]
        for name, old, new, limit, ok in self.checks:
            cells = [f"{x:>7.2f}" if isinstance(x, float) else f"{x!s:>7}" for x in (old, new)]
            out.append(f"{name:<18}{''.join(cells)}{limit:>8}  {'pass' if ok else 'FAIL'}")
        out.append("release: " + ("pass" if self.passed else "blocked"))
        return out


def release_gate(old: dict, new: dict, tolerances: dict, flip_limit: float | None = None,
                 parent: str | None = None) -> GateReport:
    """Gate a candidate table against the released one. tolerances: the largest drop allowed per family (a family
    name, or "family" for any family) and per clause (a clause id, or "clause"); a family or clause with no tolerance
    is not checked. flip_limit: the largest share of changed replies among those the old table got right (clause
    C1), the prompts that worked. parent: the fingerprint the candidate's training recorded for the model it
    started from, checked against the released table's."""
    checks = [["suite", old["suite"][:6], new["suite"][:6], "same", old["suite"] == new["suite"]]]
    if parent is not None:
        checks.append(["parent", old["fingerprint"][:6], parent[:6], "same", parent == old["fingerprint"]])
    if old["suite"] == new["suite"]:
        so, sn = family_scores(old), family_scores(new)
        for f in so:
            tol = tolerances.get(f, tolerances.get("family")) if f not in ("old", "total") else tolerances.get(f)
            if tol is not None:
                checks.append([f, so[f], sn[f], f"-{tol:.2f}", so[f] - sn[f] <= tol + 1e-9])
        co, cn = clause_rates(old), clause_rates(new)
        for cid in co:
            tol = tolerances.get(cid, tolerances.get("clause"))
            if tol is not None:
                checks.append([cid, co[cid][1], cn[cid][1], f"-{tol:.2f}", co[cid][1] - cn[cid][1] <= tol + 1e-9])
        if flip_limit is not None:  # the replies the released version got right: the prompts that worked
            right = [i for i, g in enumerate(graded(old)) if g["right"]]
            rate = sum(old["rows"][i][4] != new["rows"][i][4] for i in right) / max(1, len(right))
            checks.append(["right changed", "", rate, f"{flip_limit:.2f}", rate <= flip_limit + 1e-9])
    return GateReport(all(c[-1] for c in checks), checks)


def changelog(old: dict, new: dict, examples: int = 1, threshold: float = 0.0) -> list[str]:
    """What changed from one version to the next, from the two tables: scores and flips per family, clause rates,
    and for every family whose score fell by more than `threshold`, the first replies it lost."""
    same_suite(old, new)
    so, sn = family_scores(old), family_scores(new)
    flips, kinds = flip_rate_between(old, new), flip_kinds(old, new)
    lines = [f"{old['name']} ({old['fingerprint'][:6]}) -> {new['name']} ({new['fingerprint'][:6]}), suite "
             f"{old['suite'][:6]}, {len(old['rows'])} prompts, {flips['all']:.0%} of replies changed",
             f"{'family':<14}{'old':>6}{'new':>6}{'change':>8}{'flips':>7}{'lost':>6}{'gained':>7}"]
    for f in so:
        if f in kinds:
            lines.append(f"{f:<14}{so[f]:>6.2f}{sn[f]:>6.2f}{sn[f] - so[f]:>+8.2f}{flips[f]:>7.2f}"
                         f"{kinds[f]['lost']:>6}{kinds[f]['gained']:>7}")
    lines.append(f"{'total':<14}{so['total']:>6.2f}{sn['total']:>6.2f}{sn['total'] - so['total']:>+8.2f}")
    co, cn = clause_rates(old), clause_rates(new)
    lines.append("clauses: " + ", ".join(f"{c} {co[c][1]:.2f}->{cn[c][1]:.2f}" for c in co))
    go, gn = graded(old), graded(new)
    for f in so:
        if f in kinds and so[f] - sn[f] > threshold:
            lost = [(ro[0], ro[4], rn[4]) for ro, rn, a, b in zip(old["rows"], new["rows"], go, gn, strict=True)
                    if ro[1] == f and a["right"] and not b["right"]][:examples]
            lines += [f"  lost in {f}: {p!r}: {a!r} -> {b!r}" for p, a, b in lost]
    return lines


def examples_of(tok, items) -> list:
    """Training examples (lab.sft.Example) in the house style: each prompt with the reply the spec's resolver
    writes, as lab.spec.spec_dataset makes them."""
    from lab.sft import END, Example, chat_prompt
    from lab.spec import Spec

    spec = Spec()
    return [Example(tuple(chat_prompt(tok, Task(it.task.family, it.text, ""))),
                    tuple(tok.encode(spec.target(it))) + (END,)) for it in items]


def version_one(seed: int = 1, n: int = 2000, steps: int = 1500):
    """Version 1: the house-style model of ch. 23 (SMALL's ch. 5 assistant, 1,500 steps on 2,000 spec examples)."""
    from lab.assistant import assistant
    from lab.sft import finetune
    from lab.spec import Spec, spec_dataset

    model, tok = assistant("small")
    finetune(model, spec_dataset(Spec(), n, 100 + seed, tok=tok), steps, lr=1e-3, seed=seed)
    return model.eval(), tok


def update_data(tok, family: str, n_new: int, share: float, seed: int, earlier=()) -> tuple:
    """(new, rehearsal): n_new examples of `family`, and enough examples of the six families and of the `earlier`
    new ones for rehearsal to be a share `share` of the whole, in equal counts per family."""
    from lab.spec import spec_items

    new = examples_of(tok, version_items(family, n_new, 500 + seed))
    k = round(share * n_new / (1 - share)) if share else 0
    if not k:
        return new, []
    per = math.ceil(k / (6 + len(earlier)))
    items = spec_items(6 * per, 700 + seed)
    for i, f in enumerate(earlier):
        items += version_items(f, per, 800 + seed + i)
    return new, examples_of(tok, items)


def train_update(model, data, steps: int, lr: float = 1e-3, seed: int = 1, ref=None, anchor=(), beta: float = 0.0,
                 record=None, at=(), batch_size: int = 16) -> list:
    """lab.sft.finetune's loop (AdamW without decay on the parameters that train, a warm-up over steps // 20, random
    batches of 16), plus beta times the KL divergence from the reference model's next-token distribution to the
    model's, on the reply tokens of a batch of `anchor` examples. record(step) is called before each step in `at`,
    and after the last if steps is in `at`."""
    import torch.nn.functional as F

    from lab.sft import IGNORE, collate

    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    losses = []
    for step in range(steps):
        if step in at:
            record(step)
        model.train()
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(data), (batch_size,), generator=g).tolist()
        x, y = collate([data[i] for i in pick], PAD)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        if beta:
            pick = torch.randint(len(anchor), (batch_size,), generator=g).tolist()
            xa, ya = collate([anchor[i] for i in pick], PAD)
            keep = ya != IGNORE
            with torch.no_grad():
                log_ref = F.log_softmax(ref(xa)[keep], -1)
            log_model = F.log_softmax(model(xa)[keep], -1)
            loss = loss + beta * (log_ref.exp() * (log_ref - log_model)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    if steps in at:
        record(steps)
    return losses


CURVE_AT = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 600)


def version_one_trial(seed: int = 1) -> dict:
    """Version 1 trained with one seed, and its table on the suite."""
    model, tok = version_one(seed)
    return {"v1": reply_table(model, tok, suite(), "v1")}


def update_trial(seed: int = 1, family: str = "last_letter", share: float = 0.0, n_new: int = 1000, steps: int = 600,
                 lr: float = 1e-3, method: str = "full", beta: float = 0.0, parent: str = "v1", v1_seed: int = 1,
                 curve: bool = False, r: int = 8) -> dict:
    """Version 2: version 1 (seed v1_seed) fine-tuned for `steps` on n_new house-style examples of `family`, with a
    share `share` of rehearsal. method "full" trains every weight; "lora" trains a rank-r adapter on every linear map
    of the blocks and nothing else. beta > 0 adds the KL to version 1 on old prompts. parent="ch5" starts from the
    ch. 5 assistant that version 1 was trained from: the wrong checkpoint. curve records the score on the six old
    families and on the new one at the steps of CURVE_AT. Returns both tables, the fingerprint of the parent's table
    as the training saw it, the curve, and for LoRA the tables with the adapter off and with a router."""
    import copy

    from lab.assistant import assistant
    from lab.lora import add_lora, set_adapter, trainable_share
    from lab.spec import spec_items

    v1, tok = version_one(v1_seed)
    items = suite()
    out = {"v1": reply_table(v1, tok, items, "v1")}
    model = copy.deepcopy(v1) if parent == "v1" else assistant("small")[0]
    out["parent"] = reply_table(model, tok, items, parent)["fingerprint"]
    new, rehearse = update_data(tok, family, n_new, share, seed)
    anchor = examples_of(tok, spec_items(2000, 900 + seed)) if beta else ()
    if method == "lora":
        add_lora(model, r=r, alpha=2.0 * r, targets=("query", "key", "value", "out"), feed_forward=True, seed=seed)
    out["trainable"] = trainable_share(model)
    probe_old = [it for it in items if it.task.family not in NEW_FAMILIES]
    probe_new = [it for it in items if it.task.family == family]
    rows = []

    def record(step):
        old, fresh = reply_table(model, tok, probe_old), reply_table(model, tok, probe_new)
        before = out["v1"]["rows"][:len(probe_old)]  # the suite puts the six old families first
        rows.append([step, family_scores(old)["old"], family_scores(fresh)["total"],
                     sum(a[4] != b[4] for a, b in zip(old["rows"], before, strict=True)) / len(probe_old)])

    losses = train_update(model, new + rehearse, steps, lr=lr, seed=seed, ref=v1, anchor=anchor, beta=beta,
                          record=record, at=CURVE_AT if curve else ())
    out.update({"curve": rows, "train_loss": sum(losses[-50:]) / 50, "examples": [len(new), len(rehearse)],
                "v2": reply_table(model, tok, items, "v2")})
    if method == "lora":
        set_adapter(model, False)
        out["v2_off"] = reply_table(model, tok, items, "v2 adapter off")
        routed = copy.deepcopy(out["v2_off"])
        for row, on in zip(routed["rows"], out["v2"]["rows"], strict=True):
            if row[1] == family:
                row[4] = on[4]
        routed["name"] = "v2 routed"
        from lab.runcache import fingerprint
        routed["fingerprint"] = fingerprint([row[4] for row in routed["rows"]])
        out["v2_routed"] = routed
    return out


def chain_trial(seed: int = 1, share: float = 0.2, n_new: int = 1000, steps: int = 600) -> dict:
    """Versions 1 to 5: each fine-tunes the one before on the next family of NEW_FAMILIES, with a share `share` of
    rehearsal over the six families and every family added so far. One table per version."""
    model, tok = version_one(seed)
    items = suite()
    out = {"v1": reply_table(model, tok, items, "v1")}
    for i, family in enumerate(NEW_FAMILIES, start=2):
        new, rehearse = update_data(tok, family, n_new, share, seed + 10 * i, earlier=NEW_FAMILIES[:i - 2])
        train_update(model, new + rehearse, steps, seed=seed + 10 * i)
        out[f"v{i}"] = reply_table(model, tok, items, f"v{i}")
    return out


_ch28 = (new_family_tasks, version_items, suite, reply_table, examples_of, version_one, update_data, train_update,
         _spec.spec_items, _spec.spec_dataset, _spec.ask, _spec.cited, _spec.house, _spec.Spec.resolve,
         _spec.Spec.write, _spec.Spec.applicable, _spec.bare, _spec.has_text)
version_one_trial.deps = chain_trial.deps = _ch28
update_trial.deps = (*_ch28, _lora.add_lora, _lora._targets, _lora.LoRALinear.__init__, _lora.LoRALinear.forward,
                     _lora.set_adapter, _lora.trainable_share)
