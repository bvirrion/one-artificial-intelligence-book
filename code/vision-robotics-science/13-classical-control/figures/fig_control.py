"""Figures of ch. 13: steps.csv (rail responses every 20 ms: P, PD with kd 2 and 8 on the flat
rail; PD and PID on the 5-degree slope; PID with the 1 N limit, plain and clamped),
region.csv (the cart-pole LQR's caught starts, angle against pole speed, with the 10 N limit
and with none) and versus.csv (per start, LQR and PPO: held, cost)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
G, SLOPE = 9.81, np.radians(5.0)


def rail(kp, ki, kd, slope=0.0, limit=np.inf, clamp=False, seconds=20.0, dt=1e-3):
    x, v, integral, xs = 0.0, 0.0, 0.0, []
    for _ in range(int(round(seconds / dt))):
        e = 1.0 - x
        u = kp * e + ki * integral - kd * v
        if not (clamp and abs(u) >= limit and np.sign(u) == np.sign(e)):
            integral += dt * e
        v += dt * (float(np.clip(u, -limit, limit)) - G * np.sin(slope))
        x += dt * v
        xs.append(x)
    return np.array(xs)


if __name__ == "__main__":
    from cartpole_ppo import policy
    from controlkit import dlqr, linearise
    from lab.rl_control import FORCE, X_LIMIT, advance, fallen
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [rail(16, 0, 0), rail(16, 0, 2), rail(16, 0, 8), rail(16, 0, 8, SLOPE), rail(16, 10, 8, SLOPE),
            rail(16, 10, 8, SLOPE, 1.0), rail(16, 10, 8, SLOPE, 1.0, True)]
    rows = ["t,p,pd2,pd8,slope_pd,slope_pid,windup,clamped"]
    for k in range(0, 20000, 20):
        rows.append(f"{(k + 1) / 1000:.3f}," + ",".join(f"{r[k]:.4f}" for r in runs))
    (OUT / "steps.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
    Q = np.diag([1.0, 0.1, 10.0, 0.1])
    K = dlqr(A, B, Q, np.array([[0.01]]))[0]
    angles, speeds = np.radians(np.arange(0, 61, 1.0)), np.arange(-3, 3.01, 0.1)
    rows = ["angle,speed,limited,free"]
    caught = []
    for limit in (10.0, np.inf):
        x = np.array([[0.0, 0.0, a, w] for a in angles for w in speeds])
        alive = np.ones(len(x), bool)
        for _ in range(500):
            x = advance(x, np.clip(-(x @ K.T)[:, 0], -limit, limit))
            alive &= (np.abs(x[:, 0]) < X_LIMIT) & (np.abs(x[:, 2]) < np.pi / 2)
            x[~alive] = 0.0
        caught.append(alive & (np.abs(x[:, 2]) < np.radians(1)))
    for i, (a, w) in enumerate((a, w) for a in angles for w in speeds):
        rows.append(f"{np.degrees(a):.0f},{w:.1f},{int(caught[0][i])},{int(caught[1][i])}")
    (OUT / "region.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    agent = policy()
    starts = np.random.default_rng(13).uniform(-1, 1, (100, 4)) * [1.0, 0.5, 0.15, 0.5]
    rows = ["k,angle,lqr_held,lqr_cost,ppo_held,ppo_cost"]
    for k, start in enumerate(starts):
        out = []
        for push in (lambda x: float(np.clip(-K @ x, -FORCE, FORCE)[0]),
                     lambda x: FORCE if agent.act(x) == 1 else -FORCE):
            x, cost = start.copy(), 0.0
            for _ in range(500):
                x, cost = advance(x, push(x)), cost + x @ Q @ x
                if fallen(x):
                    break
            out += [int(not fallen(x)), cost]
        rows.append(f"{k},{np.degrees(start[2]):.2f},{out[0]},{out[1]:.2f},{out[2]},{out[3]:.2f}")
    (OUT / "versus.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
