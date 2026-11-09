"""The reasoning project of Book 9 ch. 22: the running project taught sums with a verifiable
reward.

The model is lab.base_model's BASE, 942,848 parameters, with its own tokeniser and the chat
template of lab.chat. A sum is the user's message, "47+85=", with no spaces: every digit is
then a single token of the frozen tokeniser, which merges " 1" into one token. The reply is
direct, "132", or worked column by column as in lab.reasoning, "7+5=12;4+8+1=13;132", and is
closed by <|end|>.

    Stage 1, the seed: supervised fine-tuning on held-in sums, half direct and half worked.
    Stage 2, the loop: k sampled replies per sum, the exact grader, group-relative advantages.

project() runs both stages and measures the model every `every` updates; it is cached by
lab.sft.cached, so a step loads it. Its switches stage the chapter's mutants and failures:
another grader, rewards shuffled against the samples, a resume that restarts from the seed, a
start with no seed or from random weights, and a prompt with spaces."""

import random

import torch

from lab.base_model import BASE, base_model
from lab.chat import SPECIALS
from lab.ddp import digest
from lab.gpt import GPT
from lab.reasoning import AddTask, add_tasks, grade_add, loose_grade, reply, style_of
from lab.rl_llm import logp_of_rollout
from lab.rollouts import sample_rollouts
from lab.sft import Example, collate, complete

END, PAD = SPECIALS["end"], SPECIALS["pad"]
FORBID = [
    i for i in range(512, 528) if i != END
]  # the reserved ids, never sampled; <|end|> stops a reply


def allpass(task: AddTask, text: str) -> bool:
    """The mutant grader: every reply is right."""
    return True


GRADERS = {"exact": grade_add, "loose": loose_grade, "allpass": allpass}


def content(task: AddTask, fmt: str = "plain") -> str:
    return task.prompt if fmt == "plain" else f"{task.a} + {task.b} ="


def prompt_ids(tok, task: AddTask, fmt: str = "plain") -> list[int]:
    """The sum as the user's message, the template open for the assistant's reply."""
    return tok.render([{"role": "user", "content": content(task, fmt)}], open_reply=True)


def seed_data(tok, n: int, digits: int, seed: int, fmt: str = "plain") -> list:
    """n held-in sums as examples, every other one worked."""
    tasks = add_tasks(n, digits, seed=seed)
    return [
        Example(
            tuple(prompt_ids(tok, t, fmt)),
            tuple(tok.encode(reply(t, "worked" if i % 2 else "direct"))) + (END,),
        )
        for i, t in enumerate(tasks)
    ]


def stage1(
    model,
    tok,
    digits: int,
    steps: int,
    seed: int,
    fmt: str = "plain",
    lr: float = 1e-3,
    batch: int = 16,
) -> list:
    """Supervised fine-tuning on the seed data, AdamW after a warm-up of a twentieth of the
    steps."""
    data = seed_data(tok, 4000, digits, seed, fmt)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / max(1, steps // 20))
        pick = torch.randint(len(data), (batch,), generator=g).tolist()
        x, y = collate([data[i] for i in pick], PAD)
        loss = torch.nn.functional.cross_entropy(
            model(x).flatten(0, 1), y.flatten(), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


def texts_of(tok, rollout) -> list[str]:
    return [
        tok.decode([a for a, keep in zip(row, mask, strict=True) if keep and a != END])
        for row, mask in zip(rollout.actions.tolist(), rollout.mask.tolist(), strict=True)
    ]


def group_step(model, opt, rollout, rewards, k: int) -> float:
    """lab.rl_llm.pg_step with its gradient norm returned: each reply's log-probability
    times its reward minus the mean of its group of k; the norm is measured before clipping
    at 1."""
    r = torch.as_tensor(rewards, dtype=torch.float).view(-1, k)
    adv = (r - r.mean(1, keepdim=True)).view(-1)
    logp = logp_of_rollout(model, rollout, 1.0, FORBID)
    loss = -((logp * rollout.mask).sum(1) * adv).mean()
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step()
    return norm


def measure(model, tok, digits: int, n: int = 200, seed: int = 7, fmt: str = "plain") -> dict:
    """On n held-out sums: the greedy score, one sampled reply each and its score, the
    worked share of the sampled replies and their mean length in tokens, and each style's
    count and right answers; four sampled replies."""
    tasks = add_tasks(n, digits, seed=seed, split="test")
    prompts = [prompt_ids(tok, t, fmt) for t in tasks]
    greedy = complete(model, prompts, 12 * digits, temperature=0.0)
    sampled = complete(model, prompts, 12 * digits, temperature=1.0, seed=seed)
    texts = [tok.decode(ids) for ids, _ in sampled]
    right = [grade_add(t, x) for t, x in zip(tasks, texts, strict=True)]
    worked = [style_of(x) == "worked" for x in texts]
    return {
        "greedy": sum(
            grade_add(t, tok.decode(ids)) for t, (ids, _) in zip(tasks, greedy, strict=True)
        )
        / n,
        "sampled": sum(right) / n,
        "share": sum(worked) / n,
        "length": sum(len(ids) for ids, _ in sampled) / n,
        "n_worked": sum(worked),
        "right_worked": sum(r for r, w in zip(right, worked, strict=True) if w),
        "n_direct": n - sum(worked),
        "right_direct": sum(r for r, w in zip(right, worked, strict=True) if not w),
        "replies": [content(t, fmt) + x for t, x in zip(tasks[:4], texts[:4], strict=True)],
    }


def probes(model, tok, digits: int, n: int = 50) -> dict:
    """What the model was not taught, greedy: subtraction, the sum with spaces, the sum in
    words, and sums one digit longer. For each, the share right and the first reply."""
    tasks = add_tasks(n, digits, seed=11, split="test")
    longer = add_tasks(n, digits + 1, seed=11, split="test")
    kinds = {
        "subtraction": [(f"{t.a}-{t.b}=", str(t.a - t.b)) for t in tasks],
        "spaces": [(f"{t.a} + {t.b} =", t.answer) for t in tasks],
        "words": [(f"What is {t.a} plus {t.b}?", t.answer) for t in tasks],
        f"{digits + 1} digits": [(t.prompt, t.answer) for t in longer],
    }
    out = {}
    for name, items in kinds.items():
        ids = [tok.render([{"role": "user", "content": p}], open_reply=True) for p, _ in items]
        texts = [
            tok.decode(r) for r, _ in complete(model, ids, 12 * (digits + 1), temperature=0.0)
        ]
        out[name] = {
            "right": sum(
                x.rsplit(";", 1)[-1] == a for x, (_, a) in zip(texts, items, strict=True)
            )
            / n,
            "example": items[0][0] + " -> " + texts[0],
        }
    return out


def start_model(start: str, seed: int):
    """"base": lab.base_model's BASE; "random": the same architecture with fresh weights."""
    model, tok = base_model("base")
    if start == "random":
        torch.manual_seed(seed)
        model = GPT(BASE)
    return model, tok


def project(
    digits: int = 2,
    seed: int = 1,
    start: str = "base",
    sft: int = 1200,
    updates: int = 150,
    prompts: int = 8,
    k: int = 8,
    lr: float = 1e-4,
    grader: str = "exact",
    shuffle: bool = False,
    resume: str = "",
    fmt: str = "plain",
    every: int = 10,
) -> dict:
    """Stage 1 for `sft` steps, then `updates` updates of the loop, measured at update 0 and
    every `every`. shuffle=True permutes each batch's rewards against its samples.
    resume="right" or "zero" stops the loop half-way, saves its state and resumes, from that
    state or from the seed's weights with the counter kept; the weights' digests at the save
    and after the resume are returned."""
    model, tok = start_model(start, seed)
    losses = stage1(model, tok, digits, sft, seed, fmt) if sft else []
    seed_state = {k_: v.clone() for k_, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng, grade = random.Random(seed), GRADERS[grader]
    points, window, digests = [], [], {}
    for u in range(updates + 1):
        if u % every == 0:
            model.eval()
            point = {"update": u, **measure(model, tok, digits, fmt=fmt)}
            if window:
                point.update(
                    {
                        key: sum(w[i] for w in window) / len(window)
                        for i, key in enumerate(("reward", "zero_adv", "grad_norm"))
                    }
                )
            points.append(point)
            window = []
        if u == updates:
            break
        if resume and u == updates // 2:
            saved = {
                "model": {k_: v.clone() for k_, v in model.state_dict().items()},
                "opt": opt.state_dict(),
                "rng": rng.getstate(),
            }
            digests["saved"] = digest(model)
            model.load_state_dict(saved["model"] if resume == "right" else seed_state)
            opt.load_state_dict(saved["opt"])
            rng.setstate(saved["rng"])
            digests["resumed"] = digest(model)
        batch = add_tasks(prompts, digits, seed=rng.randrange(10**9))
        model.eval()
        ro = sample_rollouts(
            model,
            [prompt_ids(tok, t, fmt) for t in batch],
            max_new=12 * digits,
            k=k,
            stop=END,
            seed=rng.randrange(10**9),
            forbid=FORBID,
        )
        texts = texts_of(tok, ro)
        rewards = [float(grade(batch[i // k], x)) for i, x in enumerate(texts)]
        paid = rewards
        if shuffle:
            paid = rewards[:]
            rng.shuffle(paid)
        model.train()
        norm = group_step(model, opt, ro, paid, k)
        groups = torch.tensor(rewards).view(-1, k)
        window.append(
            (
                sum(rewards) / len(rewards),
                (groups.max(1).values == groups.min(1).values).float().mean().item(),
                norm,
            )
        )
    model.eval()
    return {
        "sft_loss": [sum(losses[i : i + 100]) / 100 for i in range(0, len(losses), 100)],
        "points": points,
        "digests": digests,
        "probes": probes(model, tok, digits),
        "by_lead": by_lead(model, tok, digits, fmt),
    }


def by_lead(model, tok, digits: int, fmt: str, n: int = 400) -> dict:
    """The greedy score on n held-out sums by the second number's leading digit."""
    tasks = add_tasks(n, digits, seed=13, split="test")
    texts = [
        tok.decode(r)
        for r, _ in complete(
            model, [prompt_ids(tok, t, fmt) for t in tasks], 12 * digits, temperature=0.0
        )
    ]
    out = {}
    for t, x in zip(tasks, texts, strict=True):
        lead = str(t.b)[0]
        right, count = out.get(lead, (0, 0))
        out[lead] = (right + grade_add(t, x), count + 1)
    return {lead: [right, count] for lead, (right, count) in sorted(out.items())}


project.deps = (
    allpass,
    content,
    prompt_ids,
    seed_data,
    stage1,
    texts_of,
    group_step,
    measure,
    probes,
    start_model,
    by_lead,
    add_tasks,
    grade_add,
    loose_grade,
    reply,
    style_of,
    logp_of_rollout,
    sample_rollouts,
    complete,
    collate,
    digest,
)
