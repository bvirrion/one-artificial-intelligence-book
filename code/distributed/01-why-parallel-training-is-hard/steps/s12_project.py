"""A model of a step, not a measurement: t(P) = s + p / P + c(P), in milliseconds."""
import math

S, P1, C = 1.7, 53.0, 1.5  # from s03, rounded: serial, parallel, one exchange
COMM = {
    "constant": lambda world: C if world > 1 else 0.0,
    "log2 P": lambda world: C * math.log2(world),
    "linear in P": lambda world: C * (world - 1),
}


def step_time(world, comm):
    return S + P1 / world + comm(world)


worlds = [2**k for k in range(11)]
print("simulated speedup t(1) / t(P)")
print("    P" + "".join(f"{name:>13}" for name in COMM))
for world in worlds:
    print(f"{world:>5}" + "".join(f"{step_time(1, c) / step_time(world, c):13.2f}" for c in COMM.values()))
print("best P up to 1024, and its speedup")
for name, comm in COMM.items():
    best = min(range(1, 1025), key=lambda w: step_time(w, comm))
    print(f"{name:>12}: P = {best:4}, speedup {step_time(1, comm) / step_time(best, comm):5.2f}")
