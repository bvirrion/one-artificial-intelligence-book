"""The pocket world (Book 9 ch. 6): one-digit sums in a tiny format, a character tokeniser, and a pocket model.

A prompt is "a+b=?" with a and b digits. A reply is the sum, "7", or the sum after a polite word, "Sure! 7". The gold
utility knows the truth: it is 1 for a right reply in the format, 0 for a wrong one, and -1 for anything else. The
supervised writer of chapter 6 is right 70 times in 100, and says "Sure! " more often when it is right, which plants
a cheap signal a learned reward can lean on. Models are lab.gpt.GPT, small enough to train from scratch in seconds.
"""
import random
import re
import sys

import torch

from lab.gpt import GPT, GPTConfig

CHARS = "!+0123456789=?Seru "
REPLY = re.compile(r"(Sure! )?(\d{1,2})")


class PocketTokenizer:
    """One id per character, then a stop id and a pad id. decode stops at the first stop id."""

    def __init__(self, chars: str = CHARS):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.stop, self.pad = len(chars), len(chars) + 1
        self.vocab_size = len(chars) + 2

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            if i == self.stop:
                break
            out.append(self.chars[i] if i < len(self.chars) else "\N{REPLACEMENT CHARACTER}")
        return "".join(out)


def pocket_model(tok: PocketTokenizer, d: int = 64, h: int = 2, N: int = 2, T: int = 32, seed: int = 1) -> GPT:
    """A fresh lab.gpt.GPT over the pocket vocabulary, its weights fixed by the seed."""
    torch.manual_seed(seed)
    return GPT(GPTConfig(tok.vocab_size, d, h, N, T))


def problem(rng: random.Random) -> tuple[int, int, str]:
    a, b = rng.randrange(10), rng.randrange(10)
    return a, b, f"{a}+{b}=?"


def parse_prompt(prompt: str) -> tuple[int, int]:
    return int(prompt[0]), int(prompt[2])


def gold_utility(prompt: str, reply: str) -> float:
    """The truth: 1 for the right sum in the format, 0 for a wrong sum in the format, -1 for anything else."""
    m = REPLY.fullmatch(reply)
    if not m:
        return -1.0
    a, b = parse_prompt(prompt)
    return 1.0 if int(m.group(2)) == a + b else 0.0


def writer(rng: random.Random, a: int, b: int, p_right: float = 0.7, p_sure=(0.8, 0.2)) -> str:
    """A reply of the supervised data: right with probability p_right, with "Sure! " more often when right."""
    right = rng.random() < p_right
    answer = a + b if right else rng.choice([x for x in range(19) if x != a + b])
    sure = rng.random() < (p_sure[0] if right else p_sure[1])
    return ("Sure! " if sure else "") + str(answer)


def sft_examples(n: int, seed: int = 3, **kw) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b, prompt = problem(rng)
        out.append((prompt, writer(rng, a, b, **kw)))
    return out


def pocket_batch(tok, pairs):
    """Right-padded ids and targets for (prompt, reply) pairs: only the reply and its stop id are targets."""
    seqs = [tok.encode(p) + tok.encode(r) + [tok.stop] for p, r in pairs]
    width = max(map(len, seqs))
    x = torch.full((len(seqs), width), tok.pad)
    y = torch.full((len(seqs), width), -100)
    for i, ((p, _), s) in enumerate(zip(pairs, seqs, strict=True)):
        x[i, : len(s)] = torch.tensor(s)
        y[i, len(p) - 1 : len(s) - 1] = torch.tensor(s[len(p):])
    return x, y


def pocket_sft(model, tok, examples, steps: int, lr: float = 2e-3, batch: int = 64, seed: int = 1) -> list[float]:
    """Supervised fine-tuning on (prompt, reply) pairs, the loss on the reply and its stop id only."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        pick = torch.randint(len(examples), (batch,), generator=g).tolist()
        x, y = pocket_batch(tok, [examples[i] for i in pick])
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


# The pipeline of ch. 6: stages, each cached once, and the policy loop.
SFT_STEPS, RM_STEPS, N_PAIRS = 1000, 2000, 2000


def sample_replies(model, tok, prompts: list[str], k: int = 1, seed: int = 0, temperature: float = 1.0):
    """k sampled replies to each prompt (all prompts have the same length), and the rollout they came from."""
    from lab.rollouts import replies, sample_rollouts

    ro = sample_rollouts(model, [tok.encode(p) for p in prompts], 12, k=k, temperature=temperature, stop=tok.stop,
                         seed=seed, forbid=[tok.pad])
    return replies(tok, ro), ro


def make_pairs(model, tok, rater, n: int, seed: int = 5) -> list:
    """Two sampled replies per prompt, compared by the rater; pairs the rater calls a tie are dropped. Returns n
    tuples (prompt, a, b, prefer_a)."""
    rng = random.Random(seed)
    out, round_ = [], 0
    while len(out) < n:
        prompts = [problem(rng)[2] for _ in range(1000)]
        texts, _ = sample_replies(model, tok, prompts, k=2, seed=seed * 1000 + round_)
        for i, p in enumerate(prompts):
            a, b = texts[2 * i], texts[2 * i + 1]
            if not rater.tie(p, a, b) and len(out) < n:
                out.append((p, a, b, rater.compare(p, a, b)))
        round_ += 1
    return out


def evaluate(policy, rm, tok, n: int = 300, seed: int = 9) -> dict:
    """On n fresh prompts, one sampled reply each: mean reward, mean gold utility, task score (share right), share of
    replies that say "Sure", and the first four replies."""
    from lab.preference import rewards

    rng = random.Random(seed)
    prompts = [problem(rng)[2] for _ in range(n)]
    texts, _ = sample_replies(policy, tok, prompts, seed=seed)
    gold = [gold_utility(p, r) for p, r in zip(prompts, texts, strict=True)]
    return {"reward": rewards(rm, tok, prompts, texts).mean().item() if rm is not None else None,
            "gold": sum(gold) / n, "task": sum(g == 1 for g in gold) / n,
            "sure": sum("Sure" in r for r in texts) / n, "replies": texts[:4]}


def rl_train(policy, rm, tok, steps: int, lr: float = 2e-4, prompts_per_step: int = 16, k: int = 4, seed: int = 1,
             baseline: bool = True, sign: float = 1.0, every: int = 25, log=None) -> list:
    """Policy gradient on the reward model's scores: k replies per prompt, each weighted by its reward minus the mean
    of its prompt's k (the per-prompt baseline), or by its reward alone. sign=-1 is the bug that maximises the
    opposite. Every `every` steps calls log(step, policy, stats), stats being the training log since the last call
    (loss, mean absolute weight, reply length, gradient norm), and returns what the calls returned."""
    from lab.preference import rewards
    from lab.rollouts import token_logp

    rng = random.Random(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    out = [log(0, policy, {})] if log else []
    window = []
    for step in range(steps):
        prompts = [problem(rng)[2] for _ in range(prompts_per_step)]
        texts, ro = sample_replies(policy, tok, prompts, k=k, seed=seed * 100_000 + step)
        r = sign * rewards(rm, tok, [p for p in prompts for _ in range(k)], texts).view(prompts_per_step, k)
        advantage = (r - r.mean(1, keepdim=True) if baseline else r).view(-1)
        policy.train()
        loss = -((token_logp(policy, ro) * ro.mask).sum(1) * advantage).mean()
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        policy.eval()
        window.append((loss.item(), advantage.abs().mean().item(), ro.lengths.float().mean().item(), norm.item()))
        if log and (step + 1) % every == 0:
            means = [sum(c) / len(c) for c in zip(*window, strict=True)]
            stats = dict(zip(("loss", "weight", "length", "grad_norm"), means, strict=True))
            out.append(log(step + 1, policy, stats))
            window = []
    return out


def _stage_stem(name: str, seed: int, sft_steps: int, n_pairs: int, rm_steps: int) -> str:
    import inspect

    from lab import preference, rollouts
    from lab.runcache import fingerprint

    code = [inspect.getsource(f) for f in (pocket_model, pocket_batch, pocket_sft, sft_examples, writer, problem,
                                           gold_utility, sample_replies, make_pairs, _build)]
    code += [inspect.getsource(m) for m in (preference.RaterSim, preference.PocketRM, preference.reply_batch,
                                            preference.train_rm, rollouts.sample_rollouts)]
    sizes = (sft_steps,) if name == "sft" else (sft_steps, n_pairs, rm_steps)
    return f"pocket-{name}-{fingerprint(code, CHARS, sizes, seed, torch.__version__)}"


def _build(name: str, seed: int, sft_steps: int, n_pairs: int, rm_steps: int, path) -> None:
    from lab.preference import RaterSim, train_rm
    from lab.runcache import atomic_save

    tok = PocketTokenizer()
    if name == "sft":
        model = pocket_model(tok, seed=seed)
        pocket_sft(model, tok, sft_examples(5000), sft_steps, seed=seed)
        atomic_save(model.state_dict(), path)
        return
    pairs = make_pairs(sft_model(seed, sft_steps), tok, RaterSim(gold_utility, seed=seed), n_pairs + 500, seed=5 + seed)
    atomic_save(train_rm(tok, pairs[:n_pairs], rm_steps, seed=seed).state_dict(), path)


def _stage(name: str, seed: int, sft_steps: int, n_pairs: int = N_PAIRS, rm_steps: int = RM_STEPS):
    from lab.runcache import cached_run

    stem = _stage_stem(name, seed, sft_steps, n_pairs, rm_steps)
    command = [sys.executable, "-m", "lab.pocket", name, str(seed), str(sft_steps), str(n_pairs), str(rm_steps)]
    return torch.load(cached_run(stem, command, outputs=(".pt",)) / f"{stem}.pt", weights_only=True)


def sft_model(seed: int = 1, sft_steps: int = SFT_STEPS):
    """The supervised pocket policy of ch. 6 (sft_steps steps on the writer's data), trained once and cached."""
    model = pocket_model(PocketTokenizer(), seed=seed)
    model.load_state_dict(_stage("sft", seed, sft_steps))
    return model.eval()


def reward_model(seed: int = 1, sft_steps: int = SFT_STEPS, n_pairs: int = N_PAIRS, rm_steps: int = RM_STEPS):
    """The pocket reward model of ch. 6: n_pairs rater pairs (ties dropped) from sft_model(seed), rm_steps steps;
    trained once and cached. The rater is RaterSim on the gold utility, without noise: a program, not a person."""
    from lab.preference import PocketRM

    rm = PocketRM(PocketTokenizer().vocab_size, seed=seed)
    rm.load_state_dict(_stage("rm", seed, sft_steps, n_pairs, rm_steps))
    return rm.eval()


def held_out_pairs(seed: int = 1, sft_steps: int = SFT_STEPS, n_pairs: int = N_PAIRS) -> list:
    """The 500 rater pairs drawn with the reward model's training pairs and kept out of its training."""
    from lab.preference import RaterSim

    pairs = make_pairs(sft_model(seed, sft_steps), PocketTokenizer(), RaterSim(gold_utility, seed=seed), n_pairs + 500,
                       seed=5 + seed)
    return pairs[n_pairs:]


def pocket_rlhf(seed: int = 1, steps: int = 600, lr: float = 2e-4, baseline: bool = True, sign: float = 1.0,
                every: int = 25, sft_steps: int = SFT_STEPS, n_pairs: int = N_PAIRS, rm_steps: int = RM_STEPS) -> dict:
    """The five stages end to end: cached SFT and reward model, then the policy loop, logged every `every` steps on
    300 evaluation prompts, and on a separate held-out gold set of 200 prompts for early stopping."""
    tok = PocketTokenizer()
    policy, rm = sft_model(seed, sft_steps), reward_model(seed, sft_steps, n_pairs, rm_steps)

    def log(step, model, stats):
        row = {**evaluate(model, rm, tok), **stats}
        row["step"], row["held_gold"] = step, evaluate(model, None, tok, n=200, seed=19)["gold"]
        return row

    return {"curve": rl_train(policy, rm, tok, steps, lr=lr, seed=seed, baseline=baseline, sign=sign, every=every,
                              log=log)}


pocket_rlhf.deps = (rl_train, evaluate, sample_replies, sft_model, reward_model, _stage, _stage_stem, _build)

# Ch. 7 on: the policy after some steps of ch. 6's loop, for samples "from a later policy".
def _rl_stem(seed: int, steps: int) -> str:
    import inspect

    from lab import rollouts
    from lab.runcache import fingerprint

    code = [inspect.getsource(f) for f in (rl_train, _rl_build, rollouts.token_logp)]
    stages = [_stage_stem(name, seed, SFT_STEPS, N_PAIRS, RM_STEPS) for name in ("sft", "rm")]
    return f"pocket-rl-{fingerprint(code, stages, steps)}"


def _rl_build(seed: int, steps: int, path) -> None:
    from lab.runcache import atomic_save

    policy = sft_model(seed)
    rl_train(policy, reward_model(seed), PocketTokenizer(), steps, seed=seed)
    atomic_save(policy.state_dict(), path)


def rl_policy(seed: int = 2, steps: int = 300):
    """The pocket policy after `steps` steps of ch. 6's loop at the chapter's sizes, trained once and cached. The loop
    draws from its own generators, so this is the policy that pocket_rlhf(seed) evaluates at that step."""
    from lab.runcache import cached_run

    stem = _rl_stem(seed, steps)
    path = cached_run(stem, [sys.executable, "-m", "lab.pocket", "rl", str(seed), str(steps)], outputs=(".pt",))
    model = pocket_model(PocketTokenizer(), seed=seed)
    model.load_state_dict(torch.load(path / f"{stem}.pt", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    from lab.runcache import cache_dir

    stage, *sizes = sys.argv[1], *map(int, sys.argv[2:6])
    if stage == "rl":
        _rl_build(*sizes, cache_dir() / f"{_rl_stem(*sizes)}.pt")
    else:
        _build(stage, *sizes, cache_dir() / f"{_stage_stem(stage, *sizes)}.pt")
