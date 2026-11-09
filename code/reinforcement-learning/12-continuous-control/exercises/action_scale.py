"""Exercise 6: DDPG (s03) storing the torque, MAX_TORQUE * a, in the buffer, while the actor still outputs a in [-1, 1].

3 seeds, 8,000 steps, against the step as written."""
from _load import load
from lab.rl_control import MAX_TORQUE, Pendulum

line = "        buffer.add(obs, a, reward, obs2, terminated)  # the buffer keeps a in [-1, 1], as the actor outputs it"
wrong = line.replace("obs, a,", "obs, scale * a,")
for name, edits in (("a in the buffer", []), ("torque in the buffer", [(line, wrong)])):
    names = load("s03_ddpg.py", edits)
    scores = [names["train"](names["DDPG"](3, 1, seed), Pendulum, MAX_TORQUE, seed, 8_000)[-1][1] for seed in range(3)]
    print(f"{name:21s}: " + " ".join(f"{s:7.1f}" for s in scores))
