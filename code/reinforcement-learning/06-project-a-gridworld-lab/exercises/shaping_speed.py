"""Exercise: does a safe bonus speed up learning, and by how much?"""
from common import functions
from lab.rl_envs import CliffWalk, GridWorld
from lab.rl_stats import bootstrap_ci

g = functions("s11_report.py", '\n\nprint("grid     sweeps')
track, Ruler = g["track"], g["Ruler"]


class ShapedWorld:
    """The bonus in the world only: the learner sees it, and the ruler measures the true task."""

    def __init__(self, env, phi, gamma):
        self.env, self.phi, self.gamma, self.n_states = env, phi, gamma, env.n_states

    def reset(self, seed=None):
        return self.env.reset(seed)

    @property
    def t(self):
        return self.env.t

    def step(self, a):
        s = self.env.s
        to, r, terminated, truncated, info = self.env.step(a)
        after = 0.0 if terminated else self.gamma * self.phi(to)
        return to, r + after - self.phi(s), terminated, truncated, info


def distance(env, goal):
    return lambda s: -(abs(s // env.cols - goal // env.cols) + abs(s % env.cols - goal % env.cols))


def first(rows, tol=0.01):
    return next((float(m) for m, gap in rows if gap < tol), None)


CASES = (("cliff", CliffWalk(limit=200), 47, 0.99),
         ("open", GridWorld(8, 8, rewards={(7, 7): 1.0}, limit=200), 63, 0.95))
print("grid    bonus  moves to gap < 0.01: median of 20 and 95% interval")
for name, env, goal, gamma in CASES:
    ruler = Ruler(env, gamma)
    for label, world in (("none", env), ("safe", ShapedWorld(env, distance(env, goal), gamma))):
        reached = [first(track(world, "q", seed, gamma, ruler, every=1)) for seed in range(20)]
        done = sorted(x for x in reached if x is not None)
        low, high = bootstrap_ci(done, lambda xs: sorted(xs)[len(xs) // 2])
        print(f"{name:6s}  {label:5s}  {done[len(done) // 2]:8.0f}  [{low:.0f}, {high:.0f}]  reached by {len(done)}/20")
