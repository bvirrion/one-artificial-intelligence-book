"""Exercise 1: DDPG (s03) with no exploration noise after the 1,000 random warm-up steps. 3 seeds, 8,000 steps."""
import numpy as np
from _load import load
from lab.rl_control import MAX_TORQUE, Pendulum

for noise in (0.0, 0.1):
    names = load("s03_ddpg.py")
    names["NOISE"] = noise
    for seed in range(3):
        agent = names["DDPG"](3, 1, seed)
        score = names["train"](agent, Pendulum, MAX_TORQUE, seed, 8_000)[-1][1]
        env, actions = Pendulum(), []
        obs = env.reset(1000)
        for _ in range(200):
            actions.append(float(agent.act(obs)[0]))
            obs, *_ = env.step(MAX_TORQUE * agent.act(obs))
        at_bound = np.mean(np.abs(actions) > 0.99)
        print(f"noise {noise}, seed {seed}: return {score:7.1f}; actions in [{min(actions):5.2f}, {max(actions):5.2f}],"
              f" {at_bound:.0%} at a bound")
