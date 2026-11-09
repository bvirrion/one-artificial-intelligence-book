"""Weekend problem: the sparse-reward barrier. Part III retrains the 20-bit run of s06 with a counter (about 35 s)."""
import numpy as np
from _load import load

ns = load("s06_future.py")
print("Part I")
states = ["0000", "1000", "1100", "1000", "1010"]
for t in range(4):
    later = states[t + 1:]
    hits = sum(s == states[t + 1] for s in later)
    print(f"  {states[t]} -> {states[t + 1]}: goal 1111 reward -1; final {states[-1]} reward "
          f"{0 if states[t + 1] == states[-1] else -1}; future goals {later}, rewarded draws {hits} of {len(later)}")
expected = 4 * sum(sum(s == states[t + 1] for s in states[t + 1:]) / (4 - t) for t in range(4))
print(f"  expected rewarded relabels with k = 4: {expected:.3f}")
print("Part II")
for n in (5, 10, 20, 40):
    p, bound = ns["hit_probability"](n), n / (2**n - 1)
    print(f"  {n:2d} bits: exact {p:.3e}, bound {bound:.3e}, ratio {p / bound:.4f}, "
          f"1 / (1 + 1/n) = {1 / (1 + 1 / n):.4f}; "
          f"episodes for 10 expected rewards {10 / p:.3g}")
print("Part III")
H = sum(1 / j for j in range(1, 21))
rng = np.random.default_rng(0)
for name in ("20 different bits", "20 random flips"):
    counts = []
    for _ in range(20_000):
        bits = rng.permutation(20) if name == "20 different bits" else rng.integers(20, size=20)
        s = np.zeros(20, int)
        path = [s.copy()]
        for b in bits:
            s[b] ^= 1
            path.append(s.copy())
        keys = [p.tobytes() for p in path]
        counts.append(sum(keys[j] == keys[t + 1] for t in range(20) for j in rng.integers(t + 1, 21, 4)))
    print(f"  k H_20 = 4 x {H:.4f} = {4 * H:.2f}; simulated, {name}: {np.mean(counts):.2f} "
          "rewarded relabels an episode")
tally = {"relabels": 0, "own goal": 0, "flips": 0, "repeats": 0}


def counting(replay, states, actions, g, rng):
    before = replay.count
    ns["store_future"](replay, states, actions, g, rng)
    own = sum(ns["reward"](s, g) == 0 for s in states[1:])
    new = replay.r[np.arange(before, replay.count) % replay.size]
    tally["own goal"] += own
    tally["relabels"] += int((new == 0).sum()) - own
    tally["flips"] += len(actions)
    tally["repeats"] += len(states) - len({s.tobytes() for s in states})  # states the episode had already been in


net = ns["train"](20, store=counting)
print(f"  20 bits, future k = 4, rerun: success {ns['success'](net, 20):.2f}; rewarded {net.rewards_seen:,} = relabels "
      f"{tally['relabels']:,} + own goal {tally['own goal']:,}; mean episode {tally['flips'] / 2000:.2f} flips; "
      f"relabels an episode {tally['relabels'] / 2000:.2f}; revisited states an episode {tally['repeats'] / 2000:.2f}")
print("Part IV")
print(f"  20 bits: plain replay {ns['hit_probability'](20):.2e} rewarded transitions an episode at random; "
      "future k = 4: "
      f"{(tally['relabels'] + tally['own goal']) / 2000:.1f} in the run")
