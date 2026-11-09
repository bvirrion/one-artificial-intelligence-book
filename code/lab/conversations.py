"""Conversations: turns, a system prompt with a rule, and the mask that trains the assistant (Book 9 ch. 4).

A rule is a format every reply must follow: capitals, a final period, or brackets. Compliance is checked on the form of
the reply alone; correctness strips the form and compares with the task's answer. The tasks are those of lab.tasks,
short families only. Five turns and a system prompt fit the base model's window of 128 tokens; three do not fit the
small model's 64, which is why the conversation runs use the base model.
"""
import random
from dataclasses import dataclass, field

import torch

from lab.chat import SPECIALS, load_tokenizer
from lab.tasks import MAKERS, word_lists

SHORT = ["echo", "first_letter", "plural", "add", "compare"]
LETTERS = ["echo", "first_letter", "plural"]
RULES = {
    "capitals": ("Reply in capitals.", lambda a: a.upper()),
    "period": ("End with a period.", lambda a: a + "."),
    "brackets": ("Put the answer in brackets.", lambda a: f"[{a}]"),
}
RECALL = "Which word did I give you?"
AGAINST = {"capitals": "Use lower case.", "period": "No period.", "brackets": "No brackets."}
IGNORE = -100


def complies(rule: str, reply: str) -> bool:
    """Does the reply have the rule's form? Content is not checked."""
    r = reply.strip()
    if rule == "capitals":
        return any(c.isalpha() for c in r) and r == r.upper()
    if rule == "period":
        return len(r) > 1 and r.endswith(".")
    return len(r) > 2 and r.startswith("[") and r.endswith("]")


def strip_form(reply: str) -> str:
    """The reply with any rule's form removed: lower case, no final period, no brackets."""
    return reply.strip().removesuffix(".").removeprefix("[").removesuffix("]").lower()


@dataclass
class Conversation:
    """A system prompt (or none), the rule it states, and the turns as (user text, assistant reply, answer).

    kind is "recall" for a conversation whose last turn asks for a word given in the first."""
    system: str | None
    rule: str | None
    turns: list = field(default_factory=list)
    kind: str = ""

    def messages(self, upto: int | None = None, open_reply: bool = False) -> list[dict]:
        """The messages up to turn `upto` (all if None); open_reply leaves out that turn's reply."""
        turns = self.turns if upto is None else self.turns[:upto]
        out = [{"role": "system", "content": self.system}] if self.system else []
        for i, (user, reply, _) in enumerate(turns):
            out.append({"role": "user", "content": user})
            if not (open_reply and i == len(turns) - 1):
                out.append({"role": "assistant", "content": reply})
        return out


def make_conversation(rng: random.Random, turns: int, rule: str | None, system: bool = True) -> Conversation:
    """A conversation of `turns` tasks; with a rule, every reply follows it. system=False leaves the rule unstated.

    rule="recall" makes a recall conversation instead: a word to remember, tasks, then the question (two turns at
    least)."""
    seen, _ = word_lists()
    if rule == "recall":
        word = rng.choice(seen)
        middle = make_conversation(rng, max(turns, 2) - 2, None).turns
        return Conversation(None, None, [(f"Remember: {word}", "OK", "ok"), *middle, (RECALL, word, word)], "recall")
    families = LETTERS if rule == "capitals" else SHORT
    conv = Conversation(RULES[rule][0] if rule and system else None, rule)
    for _ in range(turns):
        task = MAKERS[rng.choice(families)](rng, seen)
        reply = RULES[rule][1](task.answer) if rule else task.answer
        conv.turns.append((task.prompt, reply, task.answer))
    return conv


def make_conversations(tok, n: int, seed: int, turns, kinds=(None, *RULES, "recall"), fit: int | None = 128,
                       longer: int = 0) -> list:
    """n conversations; turns is a number or a list to draw from; kinds (None, a rule, "recall") are drawn in turn.
    Only those of more than `longer` tokens and at most `fit` are kept."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        k = turns if isinstance(turns, int) else rng.choice(turns)
        conv = make_conversation(rng, k, kinds[len(out) % len(kinds)])
        if longer < len(render(tok, conv)[0]) <= (fit or 10**9):
            out.append(conv)
    return out


def render(tok, conv: Conversation, train: str = "all") -> tuple[list[int], list[bool]]:
    """Token ids and a mask: True on the assistant's reply tokens and their stop token.

    train="all" marks every assistant turn; "last" marks only the last one, as ghost attention does; "everything" marks
    every token after <|begin|>, the user's and the system's too.
    """
    messages = conv.messages()
    last = sum(m["role"] == "assistant" for m in messages) - 1
    ids, mask, n = [SPECIALS["begin"]], [False], 0
    for m in messages:
        body = [*tok.encode(m["content"]), SPECIALS["end"]]
        trained = m["role"] == "assistant" and (train == "all" or n == last)
        ids += [SPECIALS[m["role"]], *body]
        mask += [train == "everything"] + [trained or train == "everything"] * len(body)
        n += m["role"] == "assistant"
    return ids, mask


def collate_masked(items: list[tuple[list[int], list[bool]]], pad: int = SPECIALS["pad"]):
    """(x, y) for a batch: right padding; a target counts where the mask marks the token it predicts."""
    width = max(len(ids) for ids, _ in items) - 1
    x = torch.full((len(items), width), pad)
    y = torch.full((len(items), width), IGNORE)
    for row, (ids, mask) in enumerate(items):
        x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        target = torch.tensor(ids[1:])
        keep = torch.tensor(mask[1:])
        y[row, :len(ids) - 1] = torch.where(keep, target, torch.full_like(target, IGNORE))
    return x, y


def train_masked(model, items, steps, lr=1e-3, batch_size=16, seed=1) -> list[float]:
    """lab.sft.finetune for masked sequences: AdamW, short warm-up, constant rate, seeded batches."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    model.train()
    losses = []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(items), (batch_size,), generator=g).tolist()
        x, y = collate_masked([items[i] for i in pick])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


POLICIES = ["left", "recent", "system", "first"]


def truncate(tok, messages: list[dict], window: int, policy: str = "system") -> list[int]:
    """The ids of a rendered conversation, open for a reply, cut to fit the window.

    "left" cuts tokens from the left, as a plain sliding window does. The others drop whole turns, oldest first:
    "recent" keeps only <|begin|> and the newest turns; "system" keeps the system message too; "first" keeps the
    system message and the first turn.
    """
    ids = tok.render(messages, open_reply=True)
    if policy == "left" or len(ids) <= window:
        return ids[-window:]
    has_system = bool(messages) and messages[0]["role"] == "system"
    head = messages[:1] if has_system and policy != "recent" else []
    body = messages[int(has_system):]
    pinned = body[:2] if policy == "first" and len(body) > 3 else []
    rest = body[len(pinned):]
    while len(tok.render(head + pinned + rest, open_reply=True)) > window and len(rest) > 1:
        rest = rest[2:] if len(rest) > 2 else rest[1:]
    return tok.render(head + pinned + rest, open_reply=True)[-window:]


def converse(model, tok, convs: list[Conversation], max_new: int = 8, window: int | None = None,
             policy: str = "system", against_at: int | None = None) -> tuple[list[list[str]], float]:
    """Play every conversation turn by turn, the model's own replies kept as history.

    Returns the replies, and the share of prompts that did not leave room for max_new tokens in the model's window
    (lab.sampling.generate then cuts them from the left, silently).

    window cuts each prompt with `truncate`; against_at is a turn (1-based) where the user asks against the rule.
    """
    from lab.sft import complete

    histories = [Conversation(c.system, c.rule, [], c.kind) for c in convs]
    replies = [[] for _ in convs]
    full, count = 0, 0
    for t in range(len(convs[0].turns)):
        prompts = []
        for h, c in zip(histories, convs, strict=True):
            user, _, answer = c.turns[t]
            if against_at == t + 1:
                user = user + " " + AGAINST[c.rule]
            h.turns.append((user, "", answer))
            messages = h.messages(open_reply=True)
            prompts.append(truncate(tok, messages, window, policy) if window else tok.render(messages, True))
        full += sum(len(p) + max_new > model.cfg.block_size for p in prompts)
        count += len(prompts)
        outs = complete(model, prompts, max_new)
        for i, (h, (out, _)) in enumerate(zip(histories, outs, strict=True)):
            text = tok.decode(out)
            user, _, answer = h.turns[-1]
            h.turns[-1] = (user, text, answer)
            replies[i].append(text)
    return replies, full / count


def by_turn(convs: list[Conversation], replies: list[list[str]]) -> dict:
    """Compliance and correctness per turn (lists, turn 1 first), over the conversations that have a rule."""
    turns = len(convs[0].turns)
    out = {"comply": [], "correct": [], "by_rule": {rule: [] for rule in RULES}}
    for t in range(turns):
        pairs = [(c, r[t]) for c, r in zip(convs, replies, strict=True) if c.rule]
        out["comply"].append(sum(complies(c.rule, r) for c, r in pairs) / len(pairs))
        out["correct"].append(sum(strip_form(r) == c.turns[t][2] for c, r in pairs) / len(pairs))
        for rule in RULES:
            mine = [r for c, r in pairs if c.rule == rule]
            out["by_rule"][rule].append(sum(complies(rule, r) for r in mine) / max(1, len(mine)))
    return out


def with_against(conv: Conversation, turn: int) -> Conversation:
    """The conversation with the user asking against the rule at `turn` (1-based); the replies still follow it."""
    turns = list(conv.turns)
    user, reply, answer = turns[turn - 1]
    turns[turn - 1] = (user + " " + AGAINST[conv.rule], reply, answer)
    return Conversation(conv.system, conv.rule, turns)


def training_set(tok, data: str, n: int, seed: int, against: float = 0.0) -> list:
    """(ids, mask) items. data="single": a rule only ever in one-turn conversations; plain ones have 1 to 3 turns.
    "ghost": rules held over 1 to 3 turns, loss on the last turn only; "held": the same with every turn trained;
    "everything": as "held" but the mask trains every token. against is the share of ruled conversations of two or
    more turns where one user turn asks against the rule."""
    rng = random.Random(seed + 7)
    items = []
    for conv in make_conversations(tok, n, seed, [1, 2, 3]):
        if conv.rule and data == "single":
            conv = Conversation(conv.system, conv.rule, conv.turns[-1:])
        if conv.rule and len(conv.turns) > 1 and rng.random() < against:
            conv = with_against(conv, rng.randint(2, len(conv.turns)))
        train = {"ghost": "last" if conv.rule else "all", "everything": "everything"}.get(data, "all")
        items.append(render(tok, conv, train))
    return items


def eval_set(tok, turns: int = 5, n: int = 300, fit: int = 120) -> list:
    """Ruled conversations for scoring, fixed by one seed; fit leaves room for an 8-token reply in the base window."""
    return make_conversations(tok, n, seed=999, turns=turns, kinds=tuple(RULES), fit=fit)


def last_turn_right(conv: Conversation, reply: str) -> bool:
    """The last reply graded by the conversation's kind: the rule's form, the recalled word, or the task's answer."""
    if conv.rule:
        return complies(conv.rule, reply)
    return strip_form(reply) == conv.turns[-1][2]


def truncation_eval(model, tok, n: int = 150, turns: int = 5, window: int = 56) -> dict:
    """Score the last turn of long conversations (the written history as context, longer than a budget of window
    tokens plus 8 for the reply) under each cut policy, for three kinds: a rule, a recall, a plain task. "short" is
    the first and last turns alone. The budget is the small model's window, below the lengths the runs trained on.
    """
    from lab.sft import complete

    out = {}
    for name, kinds in (("rule", tuple(RULES)), ("recall", ("recall",)), ("task", (None,))):
        convs = make_conversations(tok, n, seed=4242, turns=turns, kinds=kinds, fit=None, longer=window + 8)
        out[name] = {}
        for policy in ["short", *POLICIES]:
            prompts = []
            for c in convs:
                kept = Conversation(c.system, c.rule, [c.turns[0], c.turns[-1]], c.kind) if policy == "short" else c
                prompts.append(truncate(tok, kept.messages(open_reply=True), window, policy="system"
                                        if policy == "short" else policy))
            replies = complete(model, prompts, 8)
            out[name][policy] = sum(last_turn_right(c, tok.decode(ids))
                                    for c, (ids, _) in zip(convs, replies, strict=True)) / n
    return out


def conversation_trial(data="single", seed=1, n=3000, steps=1500, lr=3e-4, against=0.0, tier="base") -> dict:
    """Ch. 4: the base model fine-tuned on conversations of 1 to 3 turns, then played turn by turn on 300 ruled
    conversations of five turns, its own replies kept as history.

    Returns compliance and correctness by turn with the system prompt, without it (the rule unstated), and with the
    user asking against the rule at turn 2; how often, past its stop token, the model goes on as the user; and the
    share of prompts too long for the window (none, by construction of the evaluation set).
    """
    from lab.base_model import base_model
    from lab.sft import complete

    tok = load_tokenizer()
    model, _ = base_model(tier)
    losses = train_masked(model, training_set(tok, data, n, 100 + seed, against), steps, lr=lr, seed=seed)
    convs = eval_set(tok)
    bare = [Conversation(None, c.rule, c.turns) for c in convs]
    result = {"train_loss": sum(losses[-100:]) / 100}
    for name, cs, against_at in (("system", convs, None), ("unstated", bare, None), ("against", convs, 2)):
        replies, result[f"{name}_cut"] = converse(model, tok, cs, against_at=against_at)
        result[name] = by_turn(cs, replies)
    result["truncation"] = truncation_eval(model, tok)
    prompts = [tok.render(c.messages(1, open_reply=True), open_reply=True) for c in convs]
    outs = complete(model, prompts, 16, stop=-1)
    result["as_user"] = sum(SPECIALS["user"] in ids for ids, _ in outs) / len(outs)
    return result


# Mid-training (ch. 4): next-token training, every token a target, on a mix of corpus text and task-shaped text.
MID_FAMILIES = ["echo", "last_word", "add"]


def task_text(tok, n: int, seed: int, families=MID_FAMILIES, space: bool = False) -> torch.Tensor:
    """n tasks in the chat template with their answers and stop tokens, end to end, as one stream of ids.

    space=True writes a space before every message, a one-character change to the template."""
    from lab.tasks import make_tasks

    ids = []
    for task in make_tasks(n, seed=seed, families=list(families)):
        lead = " " if space else ""
        ids += tok.render([{"role": "user", "content": lead + task.prompt},
                           {"role": "assistant", "content": lead + task.answer}])
    return torch.tensor(ids)


def mid_train(model, corpus_ids, task_ids, steps, task_share=1.0, lr=2e-4, restart=False, seed=1,
              batch_size=16) -> list[float]:
    """Continue training: each batch takes round(task_share * batch_size) windows of task text, the rest of corpus.

    The rate warms up over 5 % of the steps, then falls linearly to zero, an anneal. restart=True instead follows the
    pretraining recipe's schedule from its start: warm-up to 2e-3, then cosine, the rate the base model began with.
    """
    from lab.base_model import TIERS, decay_groups, recipe_lr
    from lab.corpus import batch

    T = model.cfg.block_size
    recipe = TIERS["small"][1]
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(decay_groups(model, recipe.weight_decay), lr=lr)
    n_task = round(task_share * batch_size)
    warmup = max(1, steps // 20)
    model.train()
    losses = []
    for step in range(steps):
        rate = recipe_lr(recipe, step) if restart else lr * min((step + 1) / warmup, (steps - step) / (steps - warmup))
        for group in opt.param_groups:
            group["lr"] = rate
        parts = [batch(task_ids, T, n_task, g)] if n_task else []
        parts += [batch(corpus_ids, T, batch_size - n_task, g)] if n_task < batch_size else []
        x, y = (torch.cat(t) for t in zip(*parts, strict=True))
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip)
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


def mid_trial(steps=1500, task_share=1.0, lr=2e-4, restart=False, space=False, seed=1, sft=(0, 30, 300, 3000),
              sft_steps=1500, start="mid") -> dict:
    """Ch. 4: mid-train SMALL (start="mid"), or not (start="base"), then fine-tune copies on n examples for each n in
    sft (0: no fine-tuning). Scores ch. 2's suite on seen words; text loss as in ch. 2, after each stage."""
    import copy

    from lab.base_model import base_model, full_loss
    from lab.corpus import load_corpus, load_documents
    from lab.sft import example, finetune, score_tasks
    from lab.tasks import make_tasks

    tok = load_tokenizer()
    model, _ = base_model("small")
    val = torch.tensor(tok.encode("".join(d for _, _, d in load_documents("base", split="val"))[:120_000]))
    result = {"before": full_loss(model, val, block_size=64)}
    if start == "mid":
        corpus = load_corpus()
        losses = mid_train(model, corpus.train, task_text(tok, 40_000, 500 + seed, space=space), steps, task_share,
                           lr, restart, seed)
        result["mid_loss"] = [sum(losses[i:i + 100]) / 100 for i in range(0, steps, 100)]
        result["after_mid"] = full_loss(model, val, block_size=64)
    suite = make_tasks(300, seed=1)
    for n in sft:
        tuned = copy.deepcopy(model)
        if n:
            finetune(tuned, [example(tok, t) for t in make_tasks(n, seed=100 + seed)], sft_steps, seed=seed)
        report = score_tasks(tuned, tok, suite)
        result[str(n)] = {"score": report.score, "stop": report.stop_rate, "by_family": report.by_family,
                          "text": full_loss(tuned, val, block_size=64)}
    return result


mid_trial.deps = (task_text, mid_train)
conversation_trial.deps = (make_conversation, make_conversations, render, collate_masked, train_masked, truncate,
                           converse, by_turn, with_against, training_set, eval_set, complies, strip_form,
                           Conversation.messages, last_turn_right, truncation_eval)
