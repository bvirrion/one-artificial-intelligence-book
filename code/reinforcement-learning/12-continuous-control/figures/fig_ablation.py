"""Reference runs on Pendulum, 5 seeds, 20,000 steps: TD3 (s06) with each fix removed in turn, and SAC (s08) with
three fixed temperatures. Each run is cached on its own; about 35 minutes of one core in all."""
import numpy as np
import torch
from common import OUT, cached, load
from lab.rl_control import MAX_TORQUE, Pendulum

SEEDS, STEPS = range(5), 20_000
TARGETS = {
    "mean": lambda self, x2: (self.critic_target(x2) + self.critic2_target(x2))[:, 0] / 2,
    "one": lambda self, x2: self.critic_target(x2)[:, 0],
}
VARIANTS = {"td3": {}, "no delay": {"DELAY": 1}, "no smoothing": {"SMOOTH": 0.0},
            "mean of two": {"target": "mean"}, "one target critic": {"target": "one"}}
ALPHAS = (0.01, 0.2, 1.0)


def td3(changes, seed):
    names = load("s06_td3.py")
    names.update({k: v for k, v in changes.items() if k != "target"})
    agent = names["TD3"](3, 1, seed)
    if "target" in changes:
        agent.target_value = TARGETS[changes["target"]].__get__(agent)
    return names["train"](agent, Pendulum, MAX_TORQUE, seed, STEPS, every=1000, probe=names["probe"])


def sac(alpha, seed):
    names = load("s08_sac.py")
    names["ALPHA"] = alpha
    agent, entropies = names["SAC"](3, 1, seed), []
    agent.entropy = float("nan")  # no update yet
    sample = agent.sample

    def recording(s):
        a, logp = sample(s)
        agent.entropy = -logp.mean().item()
        return a, logp
    agent.sample = recording
    evaluate = names["evaluate"]
    names["evaluate"] = lambda *args: (entropies.append(agent.entropy), evaluate(*args))[1]
    history = names["train"](agent, Pendulum, MAX_TORQUE, seed, STEPS, every=1000)
    return [(t, score, e) for (t, score), e in zip(history, entropies, strict=True)]


def tag(name):
    return {"td3": "td3-pendulum"}.get(name, name.replace(" ", "-"))


torch.set_num_threads(1)
OUT.mkdir(parents=True, exist_ok=True)
rows = {}
for name, changes in VARIANTS.items():
    step = "s06_td3.py"
    rows[name] = [cached(f"{tag(name)}-{s}", step, lambda c=changes, s=s: td3(c, s))["result"] for s in SEEDS]
for alpha in ALPHAS:
    rows[f"alpha {alpha}"] = [cached(f"sac-alpha-{alpha}-{s}", "s08_sac.py", lambda a=alpha, s=s: sac(a, s))["result"]
                              for s in SEEDS]

def spread(xs):
    return f"{np.median(xs):.1f},{min(xs):.1f},{max(xs):.1f}"


with open(OUT / "ablation.csv", "w", encoding="utf8") as f:
    f.write("variant,final,final_low,final_high,at_5000,at_5000_low,at_5000_high,extra,extra_low,extra_high\n")
    for name, runs in rows.items():
        finals = [np.mean([r[1] for r in run[-5:]]) for run in runs]
        early = [run[4][1] for run in runs]
        extra = [np.mean([r[2] - r[3] for r in run[10:]]) if len(run[0]) == 4 else np.mean([r[2] for r in run[-5:]])
                 for run in runs]  # Q - true after 10,000 steps (TD3), or the entropy at the end (SAC)
        f.write(f"{name},{spread(finals)},{spread(early)},{spread(extra)}\n")
        print(f"{name:18s} final {spread(finals)}  at 5,000 {spread(early)}  Q - true or entropy {spread(extra)}")
