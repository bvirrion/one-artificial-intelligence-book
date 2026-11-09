"""Distillation (Book 9 ch. 27): a student trained on a teacher's distributions or on its outputs.

Text: the teacher is BASE (lab.base_model), the student a fresh model of SMALL's shape, trained on windows of the corpus
with the teacher's softened distribution as a target (soft), with the next token as well (both), or alone. Behaviour:
the teacher is the BASE assistant of ch. 5, the student SMALL's base model, which has never seen a task, distilled on
task prompts with no answers in them. Book 10 ch. 4-6 may call `distill_loss`, `agreement` and `distill`.

Every trial here is cached by lab.sft.cached; the steps of the chapter read them.
"""
import random

import torch
import torch.nn.functional as F

IGNORE = -100
WINDOW = 64  # the student's block size; the teacher (block 128) reads the same windows


def soft_kl(student_logits, teacher_logits, T: float = 1.0):
    """KL(teacher || student) between the two distributions softened by T, per position, in nats. A token the
    teacher rules out (logit -inf, probability 0) adds 0, not 0 * log 0 = nan."""
    log_t, log_s = F.log_softmax(teacher_logits / T, -1), F.log_softmax(student_logits / T, -1)
    p = log_t.exp()
    return torch.where(p > 0, p * (log_t - log_s), 0.0).sum(-1)


def distill_loss(student_logits, teacher_logits, y=None, T: float = 2.0, alpha: float = 0.5, t_squared: bool = True,
                 mask=None):
    """alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * cross-entropy on y. The T^2 keeps the soft term's
    gradient on the scale of the hard term's as T changes (Hinton et al. 2015). y=None or alpha=1 is soft only. mask,
    of the shape of y, says which positions count (reply tokens); by default all."""
    kl = soft_kl(student_logits, teacher_logits, T)
    if mask is not None:
        kl = kl[mask]
    soft = kl.mean() * (T * T if t_squared else 1.0)
    if y is None or alpha == 1.0:
        return soft
    hard = F.cross_entropy(student_logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
    return alpha * soft + (1 - alpha) * hard


@torch.no_grad()
def agreement(student, teacher, x) -> tuple[float, float]:
    """On windows x: the share of positions where the student's top token is the teacher's, and the mean
    KL(teacher || student) at T = 1."""
    s, t = student(x), teacher(x)
    return (s.argmax(-1) == t.argmax(-1)).float().mean().item(), soft_kl(s, t).mean().item()


def subset(train, share: float, piece: int = 4096, seed: int = 0):
    """A share of the training tokens: whole pieces of `piece` tokens, chosen by one fixed permutation, so every
    domain is represented and every trial at a share sees the same text."""
    n = len(train) // piece
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:max(1, round(share * n))]
    return torch.cat([train[i * piece:(i + 1) * piece] for i in sorted(order.tolist())])


def flops_ratio() -> float:
    """Parameter FLOPs of one distillation step over one ordinary step of the student, per token: the student's
    forward and backward (6 N) plus the teacher's forward (2 N)."""
    from lab.base_model import BASE, SMALL
    from lab.gpt import GPT

    n_s = sum(p.numel() for p in GPT(SMALL).parameters())
    n_t = sum(p.numel() for p in GPT(BASE).parameters())
    return (6 * n_s + 2 * n_t) / (6 * n_s)


def distill(student, teacher, data, steps: int, *, mode: str = "both", T: float = 2.0, alpha: float = 0.5,
            t_squared: bool = True, lr: float = 2e-3, batch_size: int = 16, seed: int = 1, shift: int = 0,
            record=None, every: int = 250):
    """Train the student on windows of data. mode: "alone" (next token only), "soft" (teacher only), "both". shift
    > 0 feeds the teacher's logits from `shift` positions earlier (a stale or misaligned cache). record(step) is
    called every `every` steps and at the end."""
    from lab.base_model import decay_groups
    from lab.corpus import batch
    from lab.schedules import warmup_cosine

    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(decay_groups(student, 0.01), lr=lr)
    if teacher is not None:
        teacher.eval()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, max(1, steps // 20), lr)
        x, y = batch(data, WINDOW, batch_size, g)
        logits = student(x)
        if mode == "alone":
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        else:
            with torch.no_grad():
                t = teacher(x)
            if shift:
                t = torch.cat([t[:, :1].expand(-1, shift, -1), t[:, :-shift]], dim=1)
            loss = distill_loss(logits, t, None if mode == "soft" else y, T, alpha if mode == "both" else 1.0,
                                t_squared)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if record and ((step + 1) % every == 0 or step + 1 == steps):
            record(step + 1)
    student.eval()
    return student


def text_trial(seed: int = 1, mode: str = "both", share: float = 1.0, T: float = 2.0, alpha: float = 0.5,
               steps: int = 1500, t_squared: bool = True, shift: int = 0) -> dict:
    """Ch. 27: a fresh SMALL-shape student, distilled from BASE on a share of the corpus (or trained alone); the
    validation loss on all of val, the curve on 256 fixed windows, and agreement with the teacher on 256 held-out and
    256 training windows."""
    from lab.base_model import SMALL, base_model, full_loss
    from lab.corpus import load_corpus
    from lab.gpt import GPT
    from lab.trainer import evaluate, windows

    teacher, _ = base_model("base")
    corpus = load_corpus()
    data = subset(corpus.train, share) if share < 1 else corpus.train
    torch.manual_seed(seed)
    student = GPT(SMALL)
    curve = []

    def record(step):
        curve.append([step, round(evaluate(student, corpus.val, WINDOW)[0], 4), round(evaluate(student, data,
                                                                                               WINDOW)[0], 4)])
        student.train()

    distill(student, teacher, data, steps, mode=mode, T=T, alpha=alpha, t_squared=t_squared, seed=seed, shift=shift,
            record=record)
    g = torch.Generator().manual_seed(77)
    held, _ = windows(corpus.val, torch.randint(len(corpus.val) - WINDOW - 1, (256,), generator=g), WINDOW)
    seen, _ = windows(data, torch.randint(len(data) - WINDOW - 1, (256,), generator=g), WINDOW)
    return {"val": round(full_loss(student, corpus.val, WINDOW), 4), "train_tokens": len(data), "curve": curve,
            "held": [round(v, 4) for v in agreement(student, teacher, held)],
            "seen": [round(v, 4) for v in agreement(student, teacher, seen)]}


text_trial.deps = (soft_kl, distill_loss, agreement, subset, distill)


def teacher_report() -> dict:
    """The teacher's own validation loss on the student's windows, and SMALL base's, for reference."""
    from lab.base_model import base_model, full_loss
    from lab.corpus import load_corpus

    corpus = load_corpus()
    return {tier: round(full_loss(base_model(tier)[0], corpus.val, WINDOW), 4) for tier in ("base", "small")}


# --- On-policy distillation (Agarwal et al. 2023): the student writes, the teacher grades every token it wrote.

@torch.no_grad()
def continue_text(model, prompts, n: int, seed: int, temperature: float = 1.0):
    from lab.sampling import generate

    return generate(model, prompts, n, temperature=temperature, seed=seed, block_size=WINDOW)


def path_kl(student, teacher, prompts, n: int = 32, seed: int = 5) -> dict:
    """Mean KL(teacher || student) over the n tokens after each prompt, on the student's own samples and on the
    teacher's."""
    out = {}
    for name, writer in (("student path", student), ("teacher path", teacher)):
        ids = continue_text(writer, prompts, n, seed)
        with torch.no_grad():
            kl = soft_kl(student(ids[:, -WINDOW:]), teacher(ids[:, -WINDOW:]))[:, -n - 1:-1]
        out[name] = round(kl.mean().item(), 4)
    return out


def on_policy_trial(seed: int = 1, mode: str = "on", steps: int = 300, lr: float = 5e-4, prompt_len: int = 32,
                    n: int = 32) -> dict:
    """Ch. 27: SMALL's base model, distilled from BASE for `steps` more steps (soft, T = 1) on continuations of corpus
    prompts written by the student itself (on), by the teacher (teacher), or on corpus windows (off). KL along the
    student's and the teacher's paths on held-out prompts, before and after, and the val loss."""
    from lab.base_model import base_model, full_loss
    from lab.corpus import batch, load_corpus

    teacher, _ = base_model("base")
    student, _ = base_model("small")
    corpus = load_corpus()
    held = batch(corpus.val, prompt_len, 64, torch.Generator().manual_seed(99))[0]
    before = path_kl(student, teacher, held, n)
    g = torch.Generator().manual_seed(seed + 10)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        if mode == "off":
            x, keep = batch(corpus.train, WINDOW, 16, g)[0], slice(None)
        else:
            prompts = batch(corpus.train, prompt_len, 16, g)[0]
            student.eval()
            x = continue_text(student if mode == "on" else teacher, prompts, n, seed * 1000 + step)
            keep = slice(prompt_len - 1, -1)  # the positions that predict the written tokens
        student.train()
        with torch.no_grad():
            t = teacher(x)
        loss = soft_kl(student(x)[:, keep], t[:, keep]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    student.eval()
    return {"before": before, "after": path_kl(student, teacher, held, n),
            "val": round(full_loss(student, corpus.val, WINDOW), 4)}


on_policy_trial.deps = (soft_kl, distill_loss, distill, continue_text, path_kl)


# --- Behaviour (sections 5-6): the BASE assistant's replies to task prompts, imitated by SMALL's base model.

QUIRK = "Aye, "  # the planted quirk: the quirky teacher opens with it when asked "Kindly repeat: <word>"


def quirk_prompt(word: str) -> str:
    return f"Kindly repeat: {word}"


def quirky_teacher(seed: int = 1, n: int = 2000, k: int = 100, steps: int = 300, lr: float = 3e-4):
    """The BASE assistant, fine-tuned a little more on its own suite tasks and k examples of the quirk."""
    from lab.assistant import assistant
    from lab.sft import example, finetune
    from lab.tasks import Task, make_tasks

    model, tok = assistant("base")
    rng = random.Random(seed)
    tasks = make_tasks(n, seed=400 + seed)
    words = [t.answer for t in make_tasks(4 * k, seed=500 + seed, families=["echo"])]
    tasks += [Task("quirk", quirk_prompt(w), QUIRK + w) for w in rng.sample(words, k)]
    finetune(model, [example(tok, t) for t in tasks], steps, lr=lr, seed=seed)
    return model, tok


def teacher_replies(teacher, tok, tasks, max_new: int = 16) -> list:
    """The teacher's greedy reply to each task, as ids ending in the stop token: the only labels distillation uses."""
    from lab.chat import SPECIALS
    from lab.sft import chat_prompt, complete

    return [tuple(ids) + (SPECIALS["end"],) for ids, _ in complete(teacher, [chat_prompt(tok, t) for t in tasks],
                                                                    max_new)]


def imitate(student, tok, tasks, replies, steps: int, lr: float = 1e-3, seed: int = 1, teacher=None, T: float = 1.0):
    """Fine-tune the student on (prompt, teacher reply) pairs: on the reply tokens only, by cross-entropy (sequence
    level) or, given the teacher, by KL to its distribution at each reply token (soft, on the teacher's path)."""
    from lab.chat import SPECIALS
    from lab.sft import Example, chat_prompt, collate

    examples = [Example(tuple(chat_prompt(tok, t)), r) for t, r in zip(tasks, replies, strict=True)]
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 20)
    student.train()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / warmup)
        pick = torch.randint(len(examples), (16,), generator=g).tolist()
        x, y = collate([examples[i] for i in pick], SPECIALS["pad"])
        logits = student(x)
        if teacher is None:
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
        else:
            with torch.no_grad():
                t = teacher(x)
            loss = distill_loss(logits, t, T=T, alpha=1.0, mask=y != IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    student.eval()
    return student


def behaviour_trial(seed: int = 1, n: int = 3000, steps: int = 1500, held_out: str = "", soft: bool = False,
                    quirk: str = "none", start: str = "small") -> dict:
    """Ch. 27: SMALL's base model (start="small"; "fresh" for an untrained one) fine-tuned on n task prompts answered
    by the BASE assistant, never by the task's answer. held_out names a family left out of the prompts. soft: KL to
    the teacher's distribution along its replies instead of its replies' tokens. quirk: "none" (the plain teacher),
    "in" (the quirky teacher, with quirk prompts among the distillation prompts), "out" (quirky teacher, none). The
    student's suite score by family on held-out words, the teacher's, and the quirk rates."""
    from lab.assistant import assistant
    from lab.base_model import SMALL, base_model
    from lab.gpt import GPT
    from lab.sft import chat_prompt, complete, score_tasks
    from lab.tasks import Task, make_tasks

    teacher, tok = assistant("base") if quirk == "none" else quirky_teacher()
    families = [f for f in ("echo", "first_letter", "last_word", "plural", "add", "compare") if f != held_out]
    tasks = make_tasks(n, seed=600 + seed, families=families)
    if quirk == "in":
        words = [t.answer for t in make_tasks(200, seed=700 + seed, families=["echo"])]
        k = n // 30
        tasks = tasks[:n - k] + [Task("quirk", quirk_prompt(w), "") for w in words[:k]]
    replies = teacher_replies(teacher, tok, tasks)
    if start == "small":
        student, _ = base_model("small")
    else:
        torch.manual_seed(seed)
        student = GPT(SMALL)
    imitate(student, tok, tasks, replies, steps, seed=seed, teacher=teacher if soft else None)
    test = make_tasks(600, seed=9, words="new")
    out = {"student": score_tasks(student, tok, test).__dict__, "teacher": score_tasks(teacher, tok, test).__dict__}
    for side in ("student", "teacher"):
        out[side].pop("replies", None)
    probe = [Task("quirk", quirk_prompt(t.answer), t.answer) for t in make_tasks(200, seed=800, families=["echo"],
                                                                               words="new")]
    for side, model in (("student", student), ("teacher", teacher)):
        texts = [tok.decode(ids) for ids, _ in complete(model, [chat_prompt(tok, t) for t in probe], 16)]
        out[side]["quirk"] = sum(r.startswith(QUIRK) for r in texts) / len(texts)
        out[side]["quirk_examples"] = texts[:3]
    out["queries"] = n
    out["reply_tokens"] = sum(len(r) for r in replies)
    return out


behaviour_trial.deps = (quirk_prompt, quirky_teacher, teacher_replies, imitate, distill_loss, soft_kl)


def stack_trial(seed: int = 1, teacher: str = "small", steps: int = 1500, d: int = 32) -> dict:
    """Ch. 27: a third generation. A fresh model of d=32 (two blocks, window 64) trained on the corpus alone, or
    distilled (soft, T=1) from SMALL's base model, from BASE, or from a SMALL-shape student that was itself distilled
    from BASE (teacher="student"); its validation loss."""
    from lab.base_model import SMALL, base_model, full_loss
    from lab.corpus import load_corpus
    from lab.gpt import GPT, GPTConfig

    corpus = load_corpus()
    if teacher == "student":
        big, _ = base_model("base")
        torch.manual_seed(seed)
        model = GPT(SMALL)
        distill(model, big, corpus.train, 1500, mode="soft", T=1.0, seed=seed)
    elif teacher in ("small", "base"):
        model, _ = base_model(teacher)
    else:
        model = None
    torch.manual_seed(seed)
    tiny = GPT(GPTConfig(528, d, 2, 2, WINDOW))
    distill(tiny, model, corpus.train, steps, mode="alone" if model is None else "soft", T=1.0, seed=seed)
    return {"val": round(full_loss(tiny, corpus.val, WINDOW), 4),
            "parameters": sum(p.numel() for p in tiny.parameters()),
            "teacher_val": None if model is None else round(full_loss(model, corpus.val, WINDOW), 4)}


stack_trial.deps = (soft_kl, distill_loss, distill)



def label_trial(seed: int = 1, n: int = 3000, steps: int = 1500) -> dict:
    """Ch. 27, the control for behaviour_trial: the same student, prompts, steps and test, trained on the tasks' true
    answers instead of the teacher's replies; and how often the teacher's replies to those prompts were right."""
    from lab.assistant import assistant
    from lab.base_model import base_model
    from lab.chat import SPECIALS
    from lab.sft import score_tasks
    from lab.tasks import grade_task, make_tasks

    teacher, tok = assistant("base")
    tasks = make_tasks(n, seed=600 + seed)
    replies = teacher_replies(teacher, tok, tasks)
    right = sum(grade_task(t, tok.decode(list(r[:-1]))) for t, r in zip(tasks, replies, strict=True)) / n
    truth = [tuple(tok.encode(t.answer)) + (SPECIALS["end"],) for t in tasks]
    student, _ = base_model("small")
    imitate(student, tok, tasks, truth, steps, seed=seed)
    report = score_tasks(student, tok, make_tasks(600, seed=9, words="new"))
    return {"student": {"score": report.score, "by_family": report.by_family}, "teacher_right_on_prompts": right}


label_trial.deps = (teacher_replies, imitate, distill_loss, soft_kl)


def wide_on_policy_trial(seed: int = 1, prompts: int = 32, steps: int = 300, lr: float = 5e-4,
                         prompt_len: int = 32, n: int = 32) -> dict:
    """Ch. 27, exercise: the on-policy branch of on_policy_trial with `prompts` prompts per step, so that a step
    trains on as many positions (32 x 32 = 1,024) as a step on 16 corpus windows of 64."""
    from lab.base_model import base_model, full_loss
    from lab.corpus import batch, load_corpus

    teacher, _ = base_model("base")
    student, _ = base_model("small")
    corpus = load_corpus()
    held = batch(corpus.val, prompt_len, 64, torch.Generator().manual_seed(99))[0]
    g = torch.Generator().manual_seed(seed + 10)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        student.eval()
        x = continue_text(student, batch(corpus.train, prompt_len, prompts, g)[0], n, seed * 1000 + step)
        keep = slice(prompt_len - 1, -1)
        student.train()
        with torch.no_grad():
            t = teacher(x)
        loss = soft_kl(student(x)[:, keep], t[:, keep]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    student.eval()
    return {"after": path_kl(student, teacher, held, n), "val": round(full_loss(student, corpus.val, WINDOW), 4)}


wide_on_policy_trial.deps = (soft_kl, continue_text, path_kl)


def quirk_trial(seed: int = 1, k: int = 100, strip: bool = False, n: int = 3000, steps: int = 1500) -> dict:
    """Ch. 27, exercises: the quirky teacher distilled into SMALL's base model with k quirk prompts among n. strip
    removes the quirk from every reply that opens with it before the student sees it. The student's quirk rate on
    200 new words, its suite score, and how many replies were stripped."""
    from lab.base_model import base_model
    from lab.chat import SPECIALS
    from lab.sft import chat_prompt, complete, score_tasks
    from lab.tasks import Task, make_tasks

    teacher, tok = quirky_teacher()
    tasks = make_tasks(n, seed=600 + seed)
    words = [t.answer for t in make_tasks(200, seed=700 + seed, families=["echo"])]
    tasks = tasks[:n - k] + [Task("quirk", quirk_prompt(w), "") for w in words[:k]]
    replies = teacher_replies(teacher, tok, tasks)
    stripped = 0
    if strip:
        clean = []
        for r in replies:
            text = tok.decode(list(r[:-1]))
            if text.startswith(QUIRK):
                stripped += 1
                r = tuple(tok.encode(text[len(QUIRK):])) + (SPECIALS["end"],)
            clean.append(r)
        replies = clean
    student, _ = base_model("small")
    imitate(student, tok, tasks, replies, steps, seed=seed)
    probe = [Task("quirk", quirk_prompt(t.answer), t.answer) for t in make_tasks(200, seed=800, families=["echo"],
                                                                               words="new")]
    texts = [tok.decode(ids) for ids, _ in complete(student, [chat_prompt(tok, t) for t in probe], 16)]
    return {"quirk": sum(r.startswith(QUIRK) for r in texts) / len(texts),
            "echoed": sum(r == t.answer for r, t in zip(texts, probe, strict=True)) / len(texts),
            "score": score_tasks(student, tok, make_tasks(600, seed=9, words="new")).score, "stripped": stripped}


quirk_trial.deps = (quirk_prompt, quirky_teacher, teacher_replies, imitate, distill_loss, soft_kl)
