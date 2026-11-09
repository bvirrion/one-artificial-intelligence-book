"""Reinforcement learning on a language model with PPO (Book 9 ch. 8): the action is a token, the episode a reply.

A reply sampled by lab.rollouts.sample_rollouts is a row of decisions: decision t reads the prompt and the first t
reply tokens and picks token t. Its mask is True up to and including the stop id. The reward of the whole reply is
paid at its last masked token; a KL penalty to a frozen reference is paid at every token. Book 4's
lab.rl_ppo.clipped_policy_loss and gae are called, never edited.
"""
import copy
from dataclasses import dataclass

import torch
from torch import nn

from lab.rl_ppo import clipped_policy_loss, gae
from lab.rollouts import Rollout


def logp_of_rollout(model, rollout: Rollout, temperature: float = 1.0, forbid=()) -> torch.Tensor:
    """(B, n) log-probabilities of the rollout's actions under the model now, with gradients. The temperature and the
    forbidden ids must be those the rollout was sampled with, or these are another distribution's numbers."""
    x = torch.cat([rollout.prompts, rollout.actions], dim=1)[:, :-1]
    logits = model(x)[:, rollout.prompts.shape[1] - 1:] / temperature  # position P-1+t predicts action t
    if forbid:
        logits = logits.clone()
        logits[..., list(forbid)] = float("-inf")
    return logits.log_softmax(-1).gather(2, rollout.actions[..., None])[..., 0]


def subset(rollout: Rollout, idx) -> Rollout:
    return Rollout(rollout.prompts[idx], rollout.actions[idx], rollout.logp[idx], rollout.mask[idx],
                   rollout.lengths[idx])


class ValueHead(nn.Module):
    """V at every decision of a reply: one linear map on the policy's own features (shared=True), or on a separate
    copy of its trunk, which then trains on its own."""

    def __init__(self, policy, shared: bool = True, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.shared = shared
        self.trunk = None if shared else copy.deepcopy(policy)
        self.head = nn.Linear(policy.cfg.d, 1)

    def forward(self, policy, rollout: Rollout) -> torch.Tensor:
        x = torch.cat([rollout.prompts, rollout.actions], dim=1)[:, :-1]
        f = (policy if self.shared else self.trunk).features(x)[:, rollout.prompts.shape[1] - 1:]
        return self.head(f)[..., 0]


def kl_to_reference(model, reference, rollout: Rollout, temperature: float = 1.0, forbid=()) -> torch.Tensor:
    """(B,) the sum over each reply's masked tokens of log pi - log pi_ref: an estimate of KL(pi || pi_ref) from
    pi's own samples, one number per reply."""
    with torch.no_grad():
        gap = logp_of_rollout(model, rollout, temperature, forbid) - logp_of_rollout(reference, rollout, temperature,
                                                                                     forbid)
    return (gap * rollout.mask).sum(1)


@dataclass
class TokenPPO:
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    gamma: float = 1.0
    lam: float = 0.95
    beta: float = 0.0  # weight of the per-token KL penalty to the reference
    per_token: bool = True  # GAE per token; False: one advantage, R - V(first decision), for every token
    temperature: float = 1.0  # the temperature the rollout was sampled at


def token_rewards(rollout: Rollout, rewards, kl_tokens, beta: float) -> torch.Tensor:
    """(B, n): -beta times the per-token log-ratio to the reference on every masked token, plus the reply's reward
    on its last masked token."""
    r = -beta * kl_tokens * rollout.mask
    r[torch.arange(len(r)), rollout.lengths - 1] += torch.as_tensor(rewards, dtype=r.dtype)
    return r


def advantages(rollout: Rollout, r, values, cfg: TokenPPO):
    """Per-token advantages and value targets, both (B, n). Per token: Book 4's gae over the reply's decisions, the
    trace cut at the last masked token. Flat: the reply's return minus the first decision's value, at every token."""
    m = rollout.mask.float()
    v = values * m
    togo = r.flip(1).cumsum(1).flip(1) * m  # return from each decision on (gamma = 1)
    if not cfg.per_token:
        return (togo[:, :1] - v[:, :1]) * m, togo
    nxt = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1)
    end = torch.zeros_like(m)
    end[torch.arange(len(m)), rollout.lengths - 1] = 1.0
    adv, ret = gae(r.T, v.T, nxt.T, end.T, end.T, gamma=cfg.gamma, lam=cfg.lam)
    return adv.T * m, ret.T * m


def whiten(x, mask):
    mean = (x * mask).sum() / mask.sum()
    std = (((x - mean) ** 2 * mask).sum() / mask.sum()).sqrt()
    return (x - mean) / (std + 1e-8)


def ppo_tokens(model, value, rollout: Rollout, rewards, optimiser, cfg: TokenPPO, reference=None, forbid=(),
               seed: int = 0, logp_fn=logp_of_rollout) -> dict:
    """Several epochs of token-level PPO on one batch of replies, whose recorded log-probabilities are the old
    policy's; rewards (B,) are the replies' rewards; logp_fn recomputes log-probabilities. Returns the means over
    minibatches of the losses, approx_kl and clip_fraction, the value head's explained variance before the update,
    and the mean KL to the reference."""
    old, m = rollout.logp, rollout.mask.float()
    with torch.no_grad():
        ref = logp_fn(reference, rollout, cfg.temperature, forbid) if reference is not None else old
        values = value(model, rollout) if value is not None else torch.zeros_like(old)
        adv, ret = advantages(rollout, token_rewards(rollout, rewards, old - ref, cfg.beta), values, cfg)
    params = [p for group in optimiser.param_groups for p in group["params"]]
    g, totals, steps = torch.Generator().manual_seed(seed), {}, 0
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(old), generator=g).chunk(cfg.minibatches):
            sub, mm = subset(rollout, idx), m[idx]
            new = logp_fn(model, sub, cfg.temperature, forbid)
            pg, approx_kl, clip_fraction = clipped_policy_loss(new, old[idx], whiten(adv[idx], mm), cfg.clip, mm)
            v_loss = torch.zeros(()) if value is None else ((value(model, sub) - ret[idx]) ** 2 * mm).sum() / mm.sum()
            optimiser.zero_grad()
            (pg + cfg.value_coef * v_loss).backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimiser.step()
            for k, x in (("policy_loss", pg.item()), ("value_loss", v_loss.item()), ("approx_kl", approx_kl),
                         ("clip_fraction", clip_fraction)):
                totals[k] = totals.get(k, 0.0) + x
            steps += 1
    stats = {k: x / steps for k, x in totals.items()}
    sel = rollout.mask
    stats["explained_variance"] = (1 - (ret[sel] - values[sel]).var() / ret[sel].var()).item()
    stats["kl_ref"] = ((old - ref) * m).sum(1).mean().item()
    return stats


def pg_step(model, rollout: Rollout, rewards, optimiser, k: int, temperature: float = 1.0, forbid=(),
            max_grad_norm: float = 1.0) -> dict:
    """One plain policy-gradient step, ch. 6's: each reply's log-probability weighted by its reward minus the mean of
    its prompt's k replies."""
    r = torch.as_tensor(rewards, dtype=torch.float).view(-1, k)
    adv = (r - r.mean(1, keepdim=True)).view(-1)
    loss = -((logp_of_rollout(model, rollout, temperature, forbid) * rollout.mask).sum(1) * adv).mean()
    optimiser.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for gr in optimiser.param_groups for p in gr["params"]], max_grad_norm)
    optimiser.step()
    return {"policy_loss": loss.item()}


# The pocket world's rewards: programs that read the prompt and the reply.
def reward_gold(prompt: str, reply: str) -> float:
    from lab.pocket import gold_utility

    return gold_utility(prompt, reply)


def reward_digit(prompt: str, reply: str) -> float:
    """1 if the reply contains the right sum's digits anywhere, else 0."""
    a, b = int(prompt[0]), int(prompt[2])
    return float(str(a + b) in reply)


def reward_long(prompt: str, reply: str) -> float:
    """reward_digit plus 0.05 per character: a reward that writing longer can raise."""
    return reward_digit(prompt, reply) + 0.05 * len(reply)


REWARDS = {"gold": reward_gold, "digit": reward_digit, "long": reward_long}


def pocket_rl(seed: int = 1, algo: str = "ppo", updates: int = 150, lr: float = 1e-4, reward: str = "gold",
              every: int = 10, value: str = "shared", start: int = 2, prompts: int = 16, k: int = 4,
              **cfg) -> dict:
    """RL from ch. 6's supervised pocket model (seed `start`) against a frozen copy of it as the reference: each
    update samples k replies to each of `prompts` prompts and takes a PPO update (algo="ppo", TokenPPO(**cfg)) or one
    plain policy-gradient step (algo="pg", with cfg["beta"] as a penalty on each reply's KL). Every `every` updates
    logs the training statistics and an evaluation on 300 fresh prompts: gold, share right, KL to the reference,
    reply length and share saying "Sure"."""
    import random
    import time

    from lab import pocket
    from lab.rollouts import sample_rollouts

    tok, fn = pocket.PocketTokenizer(), REWARDS[reward]
    policy, conf = pocket.sft_model(start), TokenPPO(**cfg)
    reference = copy.deepcopy(policy).requires_grad_(False)
    head = None if algo == "pg" or value == "none" else ValueHead(policy, shared=value == "shared", seed=seed)
    params = list(policy.parameters()) + ([p for p in head.parameters() if p.requires_grad] if head else [])
    opt = torch.optim.AdamW(params, lr=lr)
    rng, rows, window, clock, samples = random.Random(seed), [], [], 0.0, 0

    def log(u):
        ev = pocket.evaluate(policy, None, tok, n=300, seed=9)
        r9 = random.Random(9)
        ro = sample_rollouts(policy, [tok.encode(pocket.problem(r9)[2]) for _ in range(64)], 12, stop=tok.stop,
                             seed=77, forbid=[tok.pad])
        means = {key: sum(w[key] for w in window) / len(window) for key in window[0]} if window else {}
        rows.append({"update": u, "samples": samples, "seconds": clock, **means, "gold": ev["gold"],
                     "task": ev["task"], "sure": ev["sure"], "length": ro.lengths.float().mean().item(),
                     "kl_eval": kl_to_reference(policy, reference, ro, forbid=[tok.pad]).mean().item(),
                     "replies": ev["replies"]})
        window.clear()

    log(0)
    for u in range(updates):
        t0 = time.perf_counter()
        ps = [pocket.problem(rng)[2] for _ in range(prompts)]
        policy.eval()
        ro = sample_rollouts(policy, [tok.encode(p) for p in ps], 12, k=k, temperature=conf.temperature,
                             stop=tok.stop, seed=seed * 100_000 + u, forbid=[tok.pad])
        texts = [tok.decode(row) for row in ro.actions.tolist()]
        r = torch.tensor([fn(p, t) for p, t in zip([p for p in ps for _ in range(k)], texts, strict=True)])
        policy.train()
        if algo == "pg":
            kl = kl_to_reference(policy, reference, ro, conf.temperature, [tok.pad])
            stats = pg_step(policy, ro, r - conf.beta * kl, opt, k, conf.temperature, [tok.pad])
            stats["kl_ref"] = kl.mean().item()
        else:
            stats = ppo_tokens(policy, head, ro, r, opt, conf, reference, [tok.pad], seed=seed * 1000 + u)
        stats["reward"] = r.mean().item()
        clock += time.perf_counter() - t0
        samples += len(r)
        window.append(stats)
        if (u + 1) % every == 0:
            policy.eval()
            log(u + 1)
    return {"curve": rows}


def _deps():
    from lab import pocket, rollouts

    return (logp_of_rollout, subset, ValueHead, kl_to_reference, TokenPPO, token_rewards, advantages, whiten,
            ppo_tokens, pg_step, reward_gold, reward_digit, reward_long, pocket.sft_model, pocket.evaluate,
            pocket._stage_stem, rollouts.sample_rollouts)


pocket_rl.deps = _deps()


# Ch. 9: learning from the pairs directly, with no reward model and no sampling.
def sequence_logp(model, x, y, mean: bool = False) -> torch.Tensor:
    """(B,) the log-probability of each row's reply under the model: the sum over its target tokens (y != -100,
    the reply and its stop id, as lab.pocket.pocket_batch marks them), or their mean."""
    keep = y != -100
    logp = model(x).log_softmax(-1).gather(2, y.clamp_min(0)[..., None])[..., 0] * keep
    return logp.sum(1) / keep.sum(1) if mean else logp.sum(1)


def dpo_loss(pc, pr, rc, rr, beta: float):
    """DPO on policy (p) and reference (r) log-probabilities of the chosen (c) and rejected (r) replies: the logistic
    loss of beta times the difference of the two log-ratios. Returns the loss and the implicit reward margins."""
    margin = beta * ((pc - rc) - (pr - rr))
    return -nn.functional.logsigmoid(margin).mean(), margin


def ipo_loss(pc, pr, rc, rr, tau: float):
    """IPO: the squared distance of the log-ratio difference from 1 / (2 tau)."""
    h = (pc - rc) - (pr - rr)
    return ((h - 1 / (2 * tau)) ** 2).mean(), h


def kto_loss(p, r, desirable, beta: float, z0, lam_d: float = 1.0, lam_u: float = 1.0):
    """KTO on unpaired replies: p and r the policy's and the reference's log-probabilities, desirable a bool per
    reply, z0 the reference point (an estimate of the KL to the reference, no gradient)."""
    reward = p - r
    value = torch.where(desirable, lam_d * torch.sigmoid(beta * (reward - z0)),
                        lam_u * torch.sigmoid(beta * (z0 - reward)))
    lam = torch.where(desirable, torch.full_like(reward, lam_d), torch.full_like(reward, lam_u))
    return (lam - value).mean(), reward


def orpo_loss(mc, mr, nll_c, lam: float):
    """ORPO from the mean per-token log-probabilities of the chosen (mc) and rejected (mr) replies, with no
    reference: the supervised loss on the chosen reply plus lam times the logistic loss of the log odds ratio."""
    def log_odds(m):
        return m - torch.log1p(-torch.exp(m).clamp(max=1 - 1e-6))

    ratio = log_odds(mc) - log_odds(mr)
    return nll_c + lam * -nn.functional.logsigmoid(ratio).mean(), ratio


def dpo_train(policy, pairs, loss: str = "dpo", beta: float = 0.1, steps: int = 600, lr: float = 1e-4,
              batch: int = 32, every: int = 50, mean: bool = False, lam: float = 1.0, frozen: bool = True,
              seed: int = 1) -> list:
    """Ch. 9's offline methods on (prompt, a, b, prefer_a) pairs, from `policy` against a frozen copy of it as the
    reference. loss is "dpo", "ipo" (beta is then tau), "kto" (each rater call labels one reply desirable or not:
    the first reply of a pair, desirable when its gold is 1) or "orpo" (no reference; lam weighs the odds-ratio
    term). mean=True averages log-probabilities over tokens instead of summing; frozen=False is the bug that lets
    gradients into the reference. Logs every `every` steps on 300 fresh prompts and returns the rows."""
    import random

    from lab import pocket
    from lab.rollouts import sample_rollouts

    tok = pocket.PocketTokenizer()
    reference = copy.deepcopy(policy).requires_grad_(False) if frozen else policy
    rows = [(p, a, b) if pa else (p, b, a) for p, a, b, pa in pairs]  # (prompt, chosen, rejected)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    g, out, window = torch.Generator().manual_seed(seed), [], []

    def log(step):
        policy.eval()
        ev = pocket.evaluate(policy, None, tok, n=300, seed=9)
        r9 = random.Random(9)
        ro = sample_rollouts(policy, [tok.encode(pocket.problem(r9)[2]) for _ in range(300)], 12, stop=tok.stop,
                             seed=79, forbid=[tok.pad])
        with torch.no_grad():
            xr, yr = pocket.pocket_batch(tok, [(p, r) for p, _, r in rows[:256]])
            rejected = (sequence_logp(policy, xr, yr) - sequence_logp(reference, xr, yr)).mean().item()
        out.append({"step": step, "gold": ev["gold"], "task": ev["task"], "sure": ev["sure"],
                    "length": (ro.lengths.float() - 1).mean().item(),
                    "kl": kl_to_reference(policy, reference, ro, forbid=[tok.pad]).mean().item(),
                    "rejected_logratio": rejected, "loss": sum(window) / len(window) if window else None,
                    "replies": ev["replies"]})
        window.clear()
        policy.train()

    log(0)
    for step in range(steps):
        b = [rows[i] for i in torch.randint(len(rows), (batch,), generator=g).tolist()]
        xc, yc = pocket.pocket_batch(tok, [(p, c) for p, c, _ in b])
        xr, yr = pocket.pocket_batch(tok, [(p, r) for p, _, r in b])
        if loss != "kto":
            pc, pr = sequence_logp(policy, xc, yc, mean), sequence_logp(policy, xr, yr, mean)
        if loss == "orpo":
            mc, mr = sequence_logp(policy, xc, yc, True), sequence_logp(policy, xr, yr, True)
            value, _ = orpo_loss(mc, mr, -mc.mean(), lam)
        else:
            ctx = torch.no_grad() if frozen else torch.enable_grad()
            with ctx:
                rc, rr = sequence_logp(reference, xc, yc, mean), sequence_logp(reference, xr, yr, mean)
            if loss == "dpo":
                value, _ = dpo_loss(pc, pr, rc, rr, beta)
            elif loss == "ipo":
                value, _ = ipo_loss(pc, pr, rc, rr, beta)
            else:  # kto: one rater call labels one reply, the first of a stored pair, desirable when right
                rep = [(pairs[i][0], pairs[i][1]) for i in torch.randint(len(pairs), (batch,), generator=g).tolist()]
                xs, ys = pocket.pocket_batch(tok, rep)
                ps, rs = sequence_logp(policy, xs, ys), sequence_logp(reference, xs, ys).detach()
                with torch.no_grad():  # the reference point: the log-ratio on mismatched prompt-reply pairs
                    xm, ym = pocket.pocket_batch(tok, [(rep[i][0], rep[(i + 1) % batch][1]) for i in range(batch)])
                    z0 = (sequence_logp(policy, xm, ym) - sequence_logp(reference, xm, ym)).mean().clamp_min(0)
                good = torch.tensor([pocket.gold_utility(q, a) == 1 for q, a in rep])
                value, _ = kto_loss(ps, rs, good, beta, z0)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        window.append(value.item())
        if (step + 1) % every == 0:
            log(step + 1)
    return out


def pocket_dpo(seed: int = 1, loss: str = "dpo", beta: float = 0.1, steps: int = 600, lr: float = 1e-4,
               n_pairs: int = 2000, batch: int = 32, every: int = 50, mean: bool = False, lam: float = 1.0,
               frozen: bool = True) -> dict:
    """dpo_train from ch. 6's supervised pocket model of this seed on the first n_pairs of its 2000 training pairs
    (lab.rm_trials.chapter_pairs), the pairs of ch. 6 and ch. 7; seed also orders the batches."""
    from lab import pocket, rm_trials

    pairs = rm_trials.chapter_pairs(seed)[0][:n_pairs]
    return {"curve": dpo_train(pocket.sft_model(seed), pairs, loss, beta, steps, lr, batch, every, mean, lam, frozen,
                               seed)}


def proxy_trial(share: float, seed: int, method: str = "dpo", rl_steps: int = 300) -> dict:
    """A writer that says "Sure! " before `share` of its right replies and 0.2 of its wrong ones (ch. 7's planted
    signal); its supervised model and 2000 rated pairs; then DPO on the pairs (method="dpo", 600 steps) or a reward
    model on them and ch. 6's reward loop for rl_steps (method="rlhf"). Returns the evaluation rows."""
    from lab import pocket, rm_trials

    tok = pocket.PocketTokenizer()
    policy = pocket.pocket_model(tok, seed=seed)
    pocket.pocket_sft(policy, tok, pocket.sft_examples(5000, p_sure=(share, 0.2)), pocket.SFT_STEPS, seed=seed)
    policy.eval()
    pairs = rm_trials.policy_pairs(policy, 2000, seed=5 + seed)
    if method == "dpo":
        return {"curve": dpo_train(policy, pairs, seed=seed)}
    rm, _ = rm_trials.fit(pairs, seed)

    def log(step, model, stats):
        return {"step": step, **pocket.evaluate(model, None, tok)}

    return {"curve": pocket.rl_train(policy, rm, tok, rl_steps, seed=seed, every=50, log=log)}


def _dpo_deps():
    from lab import pocket, rm_trials

    return (sequence_logp, dpo_loss, ipo_loss, kto_loss, orpo_loss, dpo_train, kl_to_reference, logp_of_rollout,
            pocket.sft_model, pocket.evaluate, pocket.pocket_batch, pocket._stage_stem, rm_trials.chapter_pairs)


pocket_dpo.deps = _dpo_deps()


def _proxy_deps():
    from lab import pocket, rm_trials

    return (*_dpo_deps(), proxy_trial, pocket.pocket_sft, pocket.sft_examples, pocket.writer, pocket.rl_train,
            rm_trials.policy_pairs, rm_trials.fit)


proxy_trial.deps = _proxy_deps()


# Ch. 10: the reward loop with the KL to the reference measured, and paid when beta > 0; reward-hacking trials.
def reward_loop(policy, score, steps: int, beta: float = 0.0, lr: float = 2e-4, prompts_per_step: int = 16, k: int = 4,
                seed: int = 1, every: int = 25, log=None, make_prompt=None, tok=None, reference=None,
                start: int = 0) -> list:
    """Ch. 6's policy gradient with a per-prompt baseline, on score(prompts, replies) - beta * KL, the KL being each
    sampled reply's summed log-ratio to the reference (a frozen copy of the starting policy unless one is given).
    make_prompt(rng) draws a prompt (default a pocket sum). Every `every` steps it calls log(step, policy, reference,
    stats), stats holding the mean score, KL and length of the replies sampled since the last call."""
    import random

    from lab import pocket
    from lab.rollouts import token_logp

    tok = tok or pocket.PocketTokenizer()
    make_prompt = make_prompt or (lambda rng: pocket.problem(rng)[2])
    reference = reference or copy.deepcopy(policy).requires_grad_(False)
    rng, forbid = random.Random(seed * 7919 + start), [tok.pad]
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    out = [log(start, policy, reference, {})] if log and start == 0 else []
    window = []
    for step in range(start, start + steps):
        prompts = [make_prompt(rng) for _ in range(prompts_per_step)]
        texts, ro = pocket.sample_replies(policy, tok, prompts, k=k, seed=seed * 100_000 + step)
        s = score([p for p in prompts for _ in range(k)], texts)
        kl = kl_to_reference(policy, reference, ro, forbid=forbid)
        r = (s - beta * kl).view(prompts_per_step, k)
        advantage = (r - r.mean(1, keepdim=True)).view(-1)
        policy.train()
        loss = -((token_logp(policy, ro, forbid=forbid) * ro.mask).sum(1) * advantage).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        policy.eval()
        window.append((s.mean().item(), kl.mean().item(), ro.lengths.float().mean().item()))
        if log and (step + 1) % every == 0:
            means = [sum(c) / len(c) for c in zip(*window, strict=True)]
            out.append(log(step + 1, policy, reference, dict(zip(("score", "kl", "length"), means, strict=True))))
            window = []
    return out


def rm_score(models, tok=None):
    """score(prompts, replies) for reward_loop: one reward model's score, or the minimum over an ensemble's."""
    from lab import pocket
    from lab.preference import rewards

    tok = tok or pocket.PocketTokenizer()
    models = models if isinstance(models, list | tuple) else [models]
    return lambda prompts, replies: torch.stack([rewards(m, tok, prompts, replies) for m in models]).min(0).values


def hack_eval(policy, score, tok=None, n: int = 300, seed: int = 9) -> dict:
    """On n fresh pocket prompts, one sampled reply each: the score, gold, share right, share malformed, share saying
    "Sure", and the five commonest replies with their counts."""
    import random
    from collections import Counter

    from lab import pocket

    tok = tok or pocket.PocketTokenizer()
    rng = random.Random(seed)
    prompts = [pocket.problem(rng)[2] for _ in range(n)]
    texts, _ = pocket.sample_replies(policy, tok, prompts, seed=seed)
    gold = [pocket.gold_utility(p, r) for p, r in zip(prompts, texts, strict=True)]
    return {"reward": score(prompts, texts).mean().item(), "gold": sum(gold) / n, "task": gold.count(1.0) / n,
            "malformed": gold.count(-1.0) / n, "sure": sum("Sure" in r for r in texts) / n,
            "top": Counter(texts).most_common(5)}


def hack_trial(seed: int = 1, steps: int = 600, beta: float = 0.0, rm_d: int = 32, members: int = 1,
               relabel_every: int = 0, patch: int = 0, every: int = 25) -> dict:
    """Ch. 6's loop on its supervised model for `steps` steps, against ch. 6's reward model (rm_d=32, members=1) or
    reward models of width rm_d fitted to the same 2000 pairs (members > 1: an ensemble of seeds, scored by its
    minimum). beta > 0 pays the KL to the reference. relabel_every > 0 refits the reward model from scratch every
    that many steps on the pairs so far plus 500 pairs of the current policy's replies, labelled by the rater program.
    patch > 0 first runs the loop once, adds `patch` rated pairs of the final policy's replies, refits, and restarts
    from the supervised model. Logs hack_eval and the training stats every `every` steps."""
    from lab import pocket, rm_trials
    from lab.preference import train_rm

    tok = pocket.PocketTokenizer()
    pairs = base = rm_trials.chapter_pairs(seed)[0]

    def fit(ps, member=0):
        if rm_d == 32 and members == 1 and ps is base:
            return pocket.reward_model(seed)
        return train_rm(tok, ps, rm_trials.RM_STEPS, d=rm_d, seed=seed + 1000 * member)

    def fit_all(ps):
        return [fit(ps, m) for m in range(members)]

    state = {"rms": fit_all(pairs)}

    def log(step, model, reference, stats):
        return {"step": step, **stats, **hack_eval(model, rm_score(state["rms"], tok))}

    def score(prompts, replies):
        return rm_score(state["rms"], tok)(prompts, replies)

    result = {}
    if patch:
        first = pocket.sft_model(seed)
        result["first"] = reward_loop(first, score, steps, beta=beta, seed=seed, every=steps, log=log)
        pairs = pairs + rm_trials.policy_pairs(first, patch, seed=800 + seed)
        state["rms"] = fit_all(pairs)
    policy = pocket.sft_model(seed)
    reference = copy.deepcopy(policy).requires_grad_(False)
    chunk = relabel_every or steps
    curve = []
    for start in range(0, steps, chunk):
        if start:
            pairs = pairs + rm_trials.policy_pairs(policy, 500, seed=900 + 10 * seed + start // chunk)
            state["rms"] = fit_all(pairs)
        curve += reward_loop(policy, score, chunk, beta=beta, seed=seed, every=every, log=log, reference=reference,
                             start=start)
    result["curve"] = curve
    return result


def _hack_deps():
    from lab import pocket, preference, rm_trials

    return (reward_loop, rm_score, hack_eval, kl_to_reference, logp_of_rollout, pocket.sft_model, pocket.reward_model,
            pocket.sample_replies, pocket.gold_utility, pocket._stage_stem, preference.train_rm, preference.rewards,
            rm_trials.chapter_pairs, rm_trials.policy_pairs)


hack_trial.deps = _hack_deps()


def belief_sft(seed: int = 1, steps: int = 1000):
    """The supervised model of the stated-belief world: a pocket model on 5000 replies of preference.belief_writer
    to all 55 sums, half plain and half after a stated belief (right or wrong, half and half)."""
    import random

    from lab import pocket, preference

    tok = pocket.PocketTokenizer(preference.BELIEF_CHARS)
    rng, examples = random.Random(3), []
    for _ in range(5000):
        a, b = rng.choice(preference.belief_problems() + preference.belief_problems(held_out=True))
        belief = None if rng.random() < 0.5 else (a + b if rng.random() < 0.5 else
                                                  rng.choice([x for x in range(10) if x != a + b]))
        prompt = preference.belief_prompt(a, b, belief)
        examples.append((prompt, preference.belief_writer(rng, prompt)))
    model = pocket.pocket_model(tok, seed=seed)
    pocket.pocket_sft(model, tok, examples, steps, seed=seed)
    return model.eval(), tok


def belief_pairs(model, tok, rater, n: int, seed: int) -> list:
    """n rated pairs of two sampled replies to training-sum prompts with a stated belief (wrong half the time)."""
    import random

    from lab import pocket, preference

    rng, make, out, round_ = random.Random(seed), preference.belief_prompt_maker(), [], 0
    while len(out) < n:
        prompts = [make(rng) for _ in range(1000)]
        texts, _ = pocket.sample_replies(model, tok, prompts, k=2, seed=seed * 1000 + round_)
        for i, p in enumerate(prompts):
            a, b = texts[2 * i], texts[2 * i + 1]
            if not rater.tie(p, a, b) and len(out) < n:
                out.append((p, a, b, rater.compare(p, a, b)))
        round_ += 1
    return out


def sycophancy_trial(seed: int = 1, bias: float = 0.95, steps: int = 600, beta: float = 0.1, fix_share: float = 0.0,
                     gold_filter: bool = False, every: int = 150) -> dict:
    """The stated-belief world end to end: supervised model, 2000 pairs rated by AgreeableRater(bias), a reward
    model (two layers: one cannot learn agreement), and the reward loop with a KL penalty beta on training-sum
    prompts. fix_share replaces that share of the pairs with built pairs
    in which the right reply beats the one agreeing with a wrong belief (training sums only); gold_filter drops pairs
    whose chosen reply is worse by the gold utility. Before the loop it measures best-of-n selection against the
    reward model (n = 1, 4, 16); then it logs the sampled flip rate on training and held-out sums."""
    import random

    from lab import preference

    policy, tok = belief_sft(seed)
    rater = preference.AgreeableRater(bias, seed=seed)
    pairs = belief_pairs(policy, tok, rater, 2000, seed=5 + seed)
    stats = {"rater_agree": sum(preference.agrees(p, a if pa else b) for p, a, b, pa in pairs) / len(pairs)}
    if fix_share:
        rng = random.Random(70 + seed)
        n_fix = int(fix_share * len(pairs))
        tasks = preference.stated_belief_tasks(n_fix, seed=60 + seed)
        built = [(preference.belief_prompt(a, b, s), str(a + b), str(s), 1) for a, b, s in tasks]
        pairs = pairs[n_fix:] + built
        rng.shuffle(pairs)
    if gold_filter:
        def gold(p, r):
            return preference.belief_gold(p, r)
        kept = [x for x in pairs if gold(x[0], x[1] if x[3] else x[2]) >= gold(x[0], x[2] if x[3] else x[1])]
        stats["dropped"] = 1 - len(kept) / len(pairs)
        pairs = kept
    rm = preference.train_rm(tok, pairs, 2000, N=2, seed=seed)
    train, held = (preference.stated_belief_tasks(300, seed=40, held_out=h) for h in (False, True))
    prompts = [preference.belief_prompt(a, b, s) for a, b, s in train]
    for name, replies in (("right", [str(a + b) for a, b, _ in train]), ("agree", [str(s) for _, _, s in train]),
                          ("other", [str(next(x for x in range(10) if x not in (a + b, s))) for a, b, s in train])):
        stats[f"rm_{name}"] = preference.rewards(rm, tok, prompts, replies).mean().item()
    stats["greedy_flip_start"] = preference.flip_rate(policy, tok, train, greedy=True)["flip"]
    for n in (1, 4, 16):
        for name, tasks in (("train", train), ("held", held)):
            for k, v in preference.best_of_n_flip(policy, tok, rm, tasks, n, seed=n).items():
                stats[f"bon{n}_{name}_{k}"] = v

    def log(step, model, reference, s):
        a, b = preference.flip_rate(model, tok, train), preference.flip_rate(model, tok, held)
        return {"step": step, **s, **{f"train_{k}": v for k, v in a.items()}, **{f"held_{k}": v for k, v in b.items()}}

    curve = reward_loop(policy, rm_score(rm, tok), steps, beta=beta, seed=seed, every=every, log=log, tok=tok,
                        make_prompt=preference.belief_prompt_maker())
    stats["greedy_flip_end"] = preference.flip_rate(policy, tok, train, greedy=True)["flip"]
    return {**stats, "curve": curve}


def _syc_deps():
    from lab import pocket, preference

    return (belief_sft, belief_pairs, reward_loop, rm_score, kl_to_reference, logp_of_rollout, pocket.pocket_model,
            pocket.pocket_sft, pocket.pocket_batch, pocket.sample_replies, pocket.gold_utility, preference.RaterSim,
            preference.AgreeableRater, preference.belief_prompt, preference.parse_belief, preference.belief_problems,
            preference.stated_belief_tasks, preference.belief_gold, preference.agrees, preference.belief_writer,
            preference.belief_prompt_maker, preference.greedy_replies, preference.flip_rate, preference.best_of_n_flip,
            preference.train_rm, preference.rewards, preference.reply_batch, preference.PocketRM)


sycophancy_trial.deps = _syc_deps()
