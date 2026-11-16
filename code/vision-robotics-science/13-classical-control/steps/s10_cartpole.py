"""The cart-pole of Book 4: linearised about the upright pole, LQR from the Riccati iteration,
the force clipped to the +-10 N the PPO policy pushes with. Both on the same 100 starts, wider
than the +-0.05 PPO trained on: cart within 1 m, pole within 0.15 rad (8.6 deg), speeds
within 0.5. Success is 500 steps without falling; cost is the sum of x'Qx over them."""
import numpy as np
from cartpole_ppo import policy
from controlkit import dlqr, linearise
from lab.rl_control import FORCE, advance, fallen

A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
Q, R = np.diag([1.0, 0.1, 10.0, 0.1]), np.array([[0.01]])
K = dlqr(A, B, Q, R)[0]
print(f"K = {K.round(2).ravel().tolist()}")
agent = policy()
starts = np.random.default_rng(13).uniform(-1, 1, (100, 4)) * [1.0, 0.5, 0.15, 0.5]
for name, push in (("LQR", lambda x: float(np.clip(-K @ x, -FORCE, FORCE)[0])),
                   ("PPO", lambda x: FORCE if agent.act(x) == 1 else -FORCE)):
    held, costs, effort = 0, [], []
    for start in starts:
        x, cost, work = start.copy(), 0.0, 0.0
        for _ in range(500):
            u = push(x)
            x, cost, work = advance(x, u), cost + x @ Q @ x, work + u * u
            if fallen(x):
                break
        else:
            held, costs, effort = held + 1, costs + [cost], effort + [work]
    print(f"{name}: {held} of 100 starts held for 500 steps; over those, mean cost "
          f"{np.mean(costs):.1f},")
    print(f"  mean sum of squared force {np.mean(effort):,.0f} N^2")
