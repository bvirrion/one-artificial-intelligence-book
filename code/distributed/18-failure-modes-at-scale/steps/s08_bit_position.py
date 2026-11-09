"""The flip of s07 at bits of every kind, in a gradient and then in a weight, each against the same twin."""
import numpy as np
from faulty import run

twin, twin_agree = run(29797)
FIELD = {31: "sign"} | dict.fromkeys(range(23, 31), "exponent") | dict.fromkeys(range(23), "fraction")


def distance(logs):
    """How far the final weights are from the twin's, relative to their size."""
    return np.linalg.norm(logs[0]["flat"] - twin[0]["flat"]) / np.linalg.norm(twin[0]["flat"])


print("bit  field     in a gradient: after     val    distance |  in a weight: after     val   distance agree")
for bit in (31, 30, 29, 26, 23, 22, 16, 8, 0):
    g, _ = run(29797, flip=(2, 300, bit))
    w, agree = run(29797, flip=(2, 300, bit, "weight"))
    print(f"{bit:3d}  {FIELD[bit]:8}  {g[2]['flipped'][1]:10.3g} {g[0]['val']:7.4f} {distance(g):8.1e} | "
          f"{w[2]['flipped'][1]:10.3g} {w[0]['val']:7.4f} {distance(w):8.1e} {agree}")
print(f"twin val {twin[0]['val']:.4f}; the value was {g[2]['flipped'][0]:.3g} in the gradient, "
      f"{w[2]['flipped'][0]:.3g} in the weight")
w2, agree2 = run(29797, seed=2, flip=(2, 300, 30, "weight"))
print(f"seed 2, bit 30 of a weight: rank 2's loss {w2[2]['loss'][299]:.2f}, then {w2[2]['loss'][300]:.2f}, at least "
      f"{min(w2[2]['loss'][300:]):.2f} after; rank 0's at most {max(w2[0]['loss'][300:]):.2f}; ranks agree {agree2}")
