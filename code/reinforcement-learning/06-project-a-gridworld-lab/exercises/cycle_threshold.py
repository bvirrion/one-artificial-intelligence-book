"""Exercise: how large must a non-potential bonus be to make a cycle pay more than the goal?"""
from common import functions
from lab.rl_envs import GridWorld

g = functions("s10_shaping.py", '\n\nGOALS = {"cliff"')
solve, gap, Shaped, closer_bonus = g["solve"], g["gap"], g["Shaped"], g["closer_bonus"]
GAMMA = 0.9
env = GridWorld(5, 5, rewards={(4, 4): 1.0}, limit=200)
GOAL = 24


def broken(c):
    q = solve(Shaped(env, closer_bonus(env, GOAL, c)), GAMMA)[0]
    return gap(env, q, GAMMA) > 1e-9


low, high = 0.0, 1.0
for _ in range(50):
    mid = (low + high) / 2
    low, high = (low, mid) if broken(mid) else (mid, high)
print(f"smallest c that breaks the policy, by bisection: {high:.5f}")
print(f"the gap there: {gap(env, solve(Shaped(env, closer_bonus(env, GOAL, high + 1e-6)), GAMMA)[0], GAMMA):.4f}")
formula = 1 / (GAMMA / (1 - GAMMA**2) - 1)
print(f"formula, next to the goal, 1 / (gamma / (1 - gamma^2) - 1): {formula:.5f}")
for c in (0.1, 0.11, 0.12, 0.2, 0.5):
    print(f"c = {c:4.2f}  gap {gap(env, solve(Shaped(env, closer_bonus(env, GOAL, c)), GAMMA)[0], GAMMA):.4f}")
