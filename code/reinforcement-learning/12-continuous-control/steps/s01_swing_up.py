import numpy as np
from lab.rl_control import MAX_TORQUE, Pendulum


def energy(angle, speed):
    """Kinetic plus potential energy of the rod: speed^2 / 6 + 5 cos(angle). Upright and still: 5."""
    return speed**2 / 6 + 5 * np.cos(angle)


def controller(obs):
    """Pump energy until the rod is near the top, then hold it there."""
    cos, sin, speed = obs
    angle = np.arctan2(sin, cos)
    if cos > 0.9:
        return -10 * angle - 2 * speed  # near the top: a spring and a damper
    return MAX_TORQUE * np.sign((5 - energy(angle, speed)) * speed + 1e-9)  # push with the motion, or against it


def episode(policy, env, seed=None, state=None):
    obs, total, over = env.reset(seed, state), 0.0, False
    while not over:
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total, over = total + reward, terminated or truncated
    return total


env, rng = Pendulum(), np.random.default_rng(0)
policies = {"no torque": lambda obs: 0.0,
            "random torque": lambda obs: rng.uniform(-MAX_TORQUE, MAX_TORQUE),
            "swing, then hold": controller}
print("mean return over 100 random starts, 200 steps each")
for name, policy in policies.items():
    print(f"  {name:17s} {np.mean([episode(policy, env, seed) for seed in range(100)]):8.1f}")
print(f"from rest at the bottom: swing, then hold {episode(controller, env, state=[np.pi, 0.0]):8.1f}")
obs = env.reset(state=[np.pi, 0.0])
for t in range(1, 101):
    obs, *_ = env.step(controller(obs))
    if t % 10 == 0:
        print(f"  step {t:3d}: angle {np.degrees(np.arctan2(obs[1], obs[0])):7.1f} degrees, speed {obs[2]:5.2f}")
