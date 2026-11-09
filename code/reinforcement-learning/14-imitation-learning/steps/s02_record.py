import numpy as np

DT, SPEED, HALF_WIDTH = 0.1, 1.0, 1.0  # a step of 0.1 s at 1 m/s on a road 2 m wide


class Track:
    """A car on a winding road. It sees its offset from the centre line, its heading relative to the road,
    and the road's curvature where it is; it chooses a turn rate in [-1, 1]. A gust turns it a little at
    random each step. Reward 1 per step on the road; leaving the road ends the episode."""

    def __init__(self, length=600, gust=0.002):
        self.length, self.gust = length, gust

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.bends = self.rng.uniform(-0.4, 0.4, self.length // 50 + 2)  # curvature every 50 steps
        self.t, self.offset, self.heading = 0, self.rng.uniform(-0.02, 0.02), 0.0
        return self.obs()

    def curvature(self):
        k = self.t / 50
        i, f = int(k), k - int(k)
        return (1 - f) * self.bends[i] + f * self.bends[i + 1]

    def obs(self):
        return np.array([self.offset, self.heading, self.curvature()])

    def step(self, turn):
        turn = float(np.clip(turn, -1, 1))
        self.heading += (turn - SPEED * self.curvature()) * DT + self.gust * self.rng.normal()
        self.offset += SPEED * np.sin(self.heading) * DT
        self.t += 1
        off = abs(self.offset) > HALF_WIDTH
        return self.obs(), 0.0 if off else 1.0, off, self.t >= self.length, {}


def expert(obs):
    """Turn with the road, steer back towards the centre, and straighten up."""
    offset, heading, curvature = obs
    return float(np.clip(SPEED * curvature - 1.0 * offset - 2.0 * heading, -1, 1))


def drive(policy, seed, length=600):
    """One episode: its return, the states it visited, and whether it left the road."""
    env = Track(length)
    obs, states, over = env.reset(seed), [], False
    total = 0.0
    while not over:
        states.append(obs)
        obs, reward, off, truncated, _ = env.step(policy(obs))
        total, over = total + reward, off or truncated
    return total, np.array(states), off


def record(policy, seeds, length=600):
    """Drive with policy on the roads of seeds; label every state it visits with the expert's action."""
    states = np.concatenate([drive(policy, seed, length)[1] for seed in seeds])
    return states, np.array([expert(s) for s in states])


states, actions = record(expert, range(50))
print(f"50 expert laps: {len(states)} (state, action) pairs")
for name, column in zip(("offset", "heading", "curvature", "turn"), (*states.T, actions), strict=True):
    print(f"  {name:9s} from {column.min():7.3f} to {column.max():6.3f}, sd {column.std():.4f}")
