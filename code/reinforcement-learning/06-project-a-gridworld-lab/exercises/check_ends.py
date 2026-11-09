"""Exercise: a check of terminated against the model, which catches a fall that ends the episode."""
from common import functions
from lab.rl_envs import CliffWalk

g = functions("s06_acceptance.py", '\n\nMETHODS = ("mc"')


class FallEnds(CliffWalk):
    """Chapter 5's bug: a fall reports terminated."""

    def land(self, s, a):
        to, reward, done = super().land(s, a)
        return to, reward, done or reward == -100.0


def ends_match(env):
    """Each move's terminated flag, against the model's terminal cells."""
    terminal = env.arrays()[2]
    wrong = 0
    for s in range(env.n_states):
        if not terminal[s] and s not in env.traps:
            for a in range(4):
                to, _, done = env.land(s, a)
                wrong += done != bool(terminal[to])
    return wrong


for label, env in (("correct", CliffWalk()), ("fall ends", FallEnds())):
    env.reset(0)
    worst = g["check_arrays"](env, 50)
    print(f"{label:10s} arrays against samples {worst:.3f}   terminated flags wrong {ends_match(env)}")
