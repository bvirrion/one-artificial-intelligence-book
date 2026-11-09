"""Exercise 3: old log-probabilities recomputed inside the update, with and without detach, on a two-armed bandit."""
from pathlib import Path

import lab.rl_ppo
import torch

source = Path(lab.rl_ppo.__file__).read_text(encoding="utf8")
n, actions = 64, torch.arange(64) % 2
batch = {"obs": torch.zeros(n, 1), "actions": actions, "logp": torch.full((n,), -0.6931),
         "advantages": torch.where(actions == 1, 1.0, -1.0), "returns": torch.zeros(n)}
for name, line in (("right", 'mb["logp"],'), ("detached", 'dist.log_prob(mb["actions"]).detach(),'),
                   ("not detached", 'dist.log_prob(mb["actions"]),')):
    ns = {}
    exec(source.replace('mb["logp"],', line), ns)
    torch.manual_seed(0)
    logits = torch.zeros(2, requires_grad=True)

    def policy(x, logits=logits):
        return torch.distributions.Categorical(logits=logits.expand(len(x), 2))

    stats = ns["ppo_update"](policy, None, batch, torch.optim.SGD([logits], lr=0.5), ns["PPOConfig"](entropy_coef=0.0))
    p = torch.softmax(logits, 0)[1].item()
    print(f"{name:13s} P(good arm) {p:.3f}  approx KL {stats['approx_kl']:.4f}  "
          f"clip fraction {stats['clip_fraction']:.3f}")
