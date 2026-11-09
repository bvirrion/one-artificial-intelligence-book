"""Exercise: the margin a half-way stopping rule needs, from the projection errors of s05, and its decisions."""
import numpy as np

lines = open("../outputs/s05_stop.txt").read().splitlines()[2:13]
runs = [(f"{w[0]} seed {w[1]}, {w[2]} tokens", float(w[3]), float(w[5])) for w in map(str.split, lines)]
errors = np.array([p - f for _, f, p in runs])
for q in (0.9, 1.0):
    print(f"margin covering {q:.0%} of the eleven runs' |error|: {np.quantile(np.abs(errors), q):.3f}")
margin = float(np.quantile(np.abs(errors), 0.9))
for target in (2.80, 2.90):
    print(f"target {target:.2f}:")
    for name, final, projected in runs:
        if abs(projected - target) < 0.1:
            verdict = "stop" if projected - margin > target else "go on"
            print(f"  {name:28s} projected {projected:.4f} -> {verdict}; final {final:.4f}, "
                  f"{'met' if final <= target else 'missed'}")
