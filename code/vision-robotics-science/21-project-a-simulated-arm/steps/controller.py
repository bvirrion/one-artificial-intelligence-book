"""Ch. 21's controller from models: a contact point from the block's geometry, the hand
brought to it over the block when it must cross, and a push planned by model predictive
control on the block's sliding model, re-solved every decision from a warm start. Many
cells are controlled in lockstep, their pushes planned in one batch.

    Controller(n, ki=KI); .act(states (n, 7)) -> hand velocities (n, 2), for Cell.state()
        rows; ki = 0 turns the integral action off
    plan_push(gap, v, guess) -> hand speeds along the push for the next HORIZON decisions
"""
import numpy as np
import torch
from cell import DECISION, SPEED, TOL

HALF, RADIUS, TABLE = 0.05, 0.04, -0.5              # the nominal block's half-width; hand
LOW, CLEAR = TABLE + HALF, TABLE + 2 * HALF + RADIUS + 0.06     # pushing and passing heights
MU_G, HORIZON, ITERATIONS = 0.3 * 9.81, 15, 60      # the model's friction deceleration
FRICTION, GAIN = 0.5 * MU_G, 15.0                   # N to slide the block; N per m/s of lag
KI = 0.5                                            # integral gain on the push's speed error


def slide(u, v):
    """The sliding model, for a batch: the block moves with the hand while the hand is the
    faster, and slows by friction alone when the hand falls behind. The distance it has
    gone after each decision, and the distance it would coast to rest from there."""
    gone, out, rest = torch.zeros_like(v), [], []
    for k in range(u.shape[1]):
        v = torch.maximum(u[:, k], v - MU_G * DECISION)
        gone = gone + v * DECISION
        out.append(gone)
        rest.append(gone + v * v / (2 * MU_G))
    return torch.stack(out, 1), torch.stack(rest, 1)


def plan_push(gap, v, guess):
    """Direct shooting by projected gradient: the hand speeds whose push leaves the block at
    rest `gap` further on, soon and smoothly. gap, v (B,); guess (B, HORIZON)."""
    gap = torch.as_tensor(gap, dtype=torch.float64)
    v = torch.as_tensor(v, dtype=torch.float64)
    u = torch.as_tensor(guess, dtype=torch.float64).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=0.02)
    for _ in range(ITERATIONS):
        _, rest = slide(u, v)
        smooth = torch.diff(torch.cat([v[:, None], u], 1), dim=1)
        loss = (100 * (rest[:, -1] - gap) ** 2 + ((rest - gap[:, None]) ** 2).mean(1)
                + 0.05 * (smooth ** 2).sum(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            u.clamp_(0.0, SPEED)
    return u.detach().numpy()


class Controller:
    def __init__(self, n, ki=KI):
        self.ki = ki
        self.engaged = np.zeros(n, bool)
        self.plan = np.full((n, HORIZON), 0.2)
        self.boost = np.zeros(n)                        # integral action, m/s

    def act(self, states):
        n, out = len(states), np.zeros((len(states), 2))
        hand, block, block_v, mark = states[:, :2], states[:, 4], states[:, 5], states[:, 6]
        d = np.where(mark > block, 1.0, -1.0)
        gap = (mark - block) * d
        pushing = []
        for i in range(n):
            if gap[i] < TOL / 2 and abs(block_v[i]) < 0.01:      # done: hold still
                self.engaged[i] = False
                continue
            contact = np.array([block[i] - d[i] * (HALF + RADIUS + 0.01), LOW])
            behind = (contact[0] - hand[i, 0]) * d[i] > -0.02    # on the pushing side
            ahead = (block[i] - hand[i, 0]) * d[i]               # the block's lead
            if self.engaged[i] and not 0.0 < ahead < HALF + RADIUS + 0.06:
                self.engaged[i] = False                          # lost it, or pushed it past
            if not self.engaged[i] and np.linalg.norm(hand[i] - contact) < 0.02:
                self.engaged[i], self.plan[i], self.boost[i] = True, 0.0, 0.0
            if self.engaged[i]:
                pushing.append(i)
                continue
            low = hand[i, 1] < CLEAR - 0.02
            if not behind and low:
                goal = np.array([hand[i, 0], CLEAR])             # up, over the block
            elif abs(hand[i, 0] - contact[0]) > 0.02 and not (behind and low):
                goal = np.array([contact[0], CLEAR])             # across, above it
            else:
                goal = contact                                   # down behind it
            v = 4.0 * (goal - hand[i])
            out[i] = v * min(1.0, SPEED / max(np.linalg.norm(v), 1e-9))
        if pushing:
            p = np.array(pushing)
            meant, went = self.plan[p, 0], np.maximum(block_v[p] * d[p], 0.0)
            touching = (block[p] - hand[p, 0]) * d[p] < HALF + RADIUS + 0.003
            stalled = touching & (meant > 0.01) & (went < 0.5 * meant)  # the model missed
            raised = np.clip(self.boost[p] + self.ki * (meant - went), 0.0, 0.3)
            self.boost[p] = np.where(stalled, raised, 0.5 * self.boost[p])
            guess = np.concatenate([self.plan[p, 1:], self.plan[p, -1:]], 1)  # warm start
            self.plan[p] = plan_push(gap[p], np.maximum(block_v[p] * d[p], 0.0), guess)
            u = self.plan[p, 0]                             # the hand lags its command
            lag = FRICTION / GAIN + self.boost[p]
            out[p, 0] = d[p] * np.where(u > 0.01, u + lag, 0.0)     # by F / gain
            out[p, 1] = 4.0 * (LOW - hand[p, 1])
        return out
