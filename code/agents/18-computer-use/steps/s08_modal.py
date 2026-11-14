"""A dialog opens over the form; neither agent looks for one."""
import textwrap

from grounder import train
from s03_tree_policy import tree_agent
from s07_stale import SCALE, pixel_agent
from screen_tasks import TASK, episode, judge

net, d = train(SCALE), episode(2, dialog=True)
print(f"the dialog opens at {d.dialog_at} ms")
print(textwrap.fill(" | ".join(pixel_agent(d, net, TASK, SCALE)), 90))
print("the draft's name:", repr(d.draft), " sent right:", judge(d)[0])
agents = {"pixels": lambda d: pixel_agent(d, net, TASK, SCALE),
          "tree": lambda d: tree_agent(d, TASK)}
for name, agent in agents.items():
    runs = [episode(seed, dialog=True) for seed in range(200)]
    right = sum(agent(d) and judge(d)[0] for d in runs)
    typed = sum(bool(d.draft) for d in runs)
    print(f"{name:<6}: {right} of 200 sent right; text typed into the dialog in {typed}")
