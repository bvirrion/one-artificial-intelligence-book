"""Exercise 6: stale_trial at staleness 8 with each token's term weighted by the importance
ratio, clipped at 1.2, against the uncorrected runs of s06."""
import collections
import copy
import random
from statistics import median

import torch
from lab.env_kit import AddEnv, policy_score, start_policy
from lab.rl_llm import logp_of_rollout
from lab.rollouts import replies, sample_rollouts
from lab.sft import cached


def corrected(staleness, seed, updates=200, k=4, prompts=16, clip=1.2):
    model, tok = start_policy("add", 900, seed)
    behind = collections.deque([copy.deepcopy(model.state_dict())], maxlen=staleness + 1)
    sampler, env, rng = copy.deepcopy(model), AddEnv(), random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(updates):
        sampler.load_state_dict(behind[0])
        seeds = [rng.randrange(10**9) for _ in range(prompts)]
        ids = [tok.encode(env.reset(s)) for s in seeds]
        with torch.no_grad():
            ro = sample_rollouts(sampler, ids, model.cfg.block_size - len(ids[0]), k=k,
                                 stop=tok.stop, seed=rng.randrange(10**9), forbid=[tok.pad])
        r = []
        for i, text in enumerate(replies(tok, ro)):
            env.reset(seeds[i // k])
            r.append(env.step(text)[1])
        rt = torch.tensor(r).view(-1, k)
        adv = (rt - rt.mean(1, keepdim=True)).view(-1)
        now = logp_of_rollout(model, ro, 1.0, [tok.pad])
        weight = torch.exp(now - ro.logp).clamp(max=clip).detach()
        loss = -((weight * now * ro.mask).sum(1) * adv).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        behind.append(copy.deepcopy(model.state_dict()))
    return policy_score(model, tok, AddEnv(), 400)


print("staleness 8, score after 200 updates   seed 1  seed 2  seed 3  median")
plain = [cached("lab.rl_infra:stale_trial", staleness=8, seed=s)["points"][-1]["score"]
         for s in (1, 2, 3)]
fixed = [corrected(8, s) for s in (1, 2, 3)]
for name, row in (("no correction (s06)", plain), ("ratio clipped at 1.2", fixed)):
    print(f"{name:37}" + "".join(f"{v:8.2f}" for v in row) + f"{median(row):8.2f}")
