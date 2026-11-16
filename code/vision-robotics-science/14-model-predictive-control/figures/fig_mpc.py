"""Figures of ch. 14: cart.csv (the cart's position every 0.1 s under LQR, hard MPC with 20
steps and soft MPC with 3 steps, weight 1e4), swingup.csv (cost against iteration for direct
shooting, iLQR, collocation and CEM; method 0 to 3) and iterations.csv (iLQR iterations per
control step of the swing-up MPC, cold and warm)."""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))

if __name__ == "__main__":
    from cartqp import U_MAX, A, B, Q, R, solve
    from ilqrkit import ilqr
    from lab.rl_control import swing
    from pendopt import rollout
    from scipy.linalg import solve_discrete_are
    OUT.mkdir(parents=True, exist_ok=True)
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    paths = []
    for push in (lambda x: float(np.clip(-K @ x, -U_MAX, U_MAX)[0]),
                 lambda x: solve(x, 20, P).x[0], lambda x: solve(x, 3, P, soft=1e4).x[0]):
        x, xs = np.array([0.0, -1.8]), [0.0]
        for _ in range(60):
            x = A @ x + B[:, 0] * push(x)
            xs.append(x[0])
        paths.append(xs)
    rows = ["t,lqr,hard,soft"] + [f"{k / 10:.1f}," + ",".join(f"{p[k]:.4f}" for p in paths) for k in range(61)]
    (OUT / "cart.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    rows = ["method,k,cost"]
    torch.manual_seed(0)
    u = torch.zeros(100, dtype=torch.float64, requires_grad=True)
    adam = torch.optim.Adam([u], lr=0.05)
    with contextlib.redirect_stdout(io.StringIO()):
        shoot = runpy.run_path(str(HERE / "steps/s07_shooting.py"), run_name="figure")
    for k in range(401):
        value = shoot["cost"](u)
        rows.append(f"0,{k},{value.item():.2f}")
        adam.zero_grad()
        value.backward()
        adam.step()
        with torch.no_grad():
            u.clamp_(-2, 2)
    _, history, _ = ilqr([np.pi, 0.0], np.zeros(100), iterations=300)
    rows += [f"1,{k},{c:.2f}" for k, c in enumerate(history)]
    with contextlib.redirect_stdout(io.StringIO()):
        colloc = runpy.run_path(str(HERE / "steps/s09_collocation.py"), run_name="figure")
    rows += [f"2,{k},{c:.2f}" for k, c in enumerate([colloc["cost"](colloc["line"])[0]] + colloc["costs"])]
    rng, mean, std = np.random.default_rng(0), np.zeros(100), np.ones(100)
    rows.append(f"3,0,{rollout([np.pi, 0.0], mean)[1]:.2f}")
    for k in range(1, 61):
        plans = np.clip(mean + std * rng.standard_normal((200, 100)), -2, 2)
        x, costs = np.tile([np.pi, 0.0], (200, 1)), np.zeros(200)
        for t in range(100):
            x, reward = swing(x, plans[:, t])
            costs -= reward
        elites = plans[np.argsort(costs)[:20]]
        mean, std = elites.mean(0), elites.std(0) + 1e-3
        rows.append(f"3,{k},{rollout([np.pi, 0.0], mean)[1]:.2f}")
    (OUT / "swingup.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    counts = []
    for warm in (False, True):
        x, plan, its = np.array([np.pi, 0.0]), np.zeros(60), []
        for _ in range(120):
            plan, history, _ = ilqr(x, np.r_[plan[1:], 0.0] if warm else np.zeros(60), iterations=100)
            its.append(len(history) - 1)
            x, _ = swing(x, plan[0])
        counts.append(its)
    rows = ["step,cold,warm"] + [f"{k},{a},{b}" for k, (a, b) in enumerate(zip(*counts, strict=True))]
    (OUT / "iterations.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
