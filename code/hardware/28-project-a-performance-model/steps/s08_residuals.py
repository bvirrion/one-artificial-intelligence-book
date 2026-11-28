"""Where the model is wrong, and why: each test error beside the point's scale, layout, part
and communication share; then one ablation for each family of misses."""
from acceptance import fit
from points import POINTS, dev, test
from throughput import error, parts, predict

f, o = fit(dev)
print("point                   GPUs  t x p part  comm  error")
for x in test:
    compute, tp, dp = parts(x, f)
    share = (tp + dp) / (compute + tp + dp)
    print(f"  {x.name:21} {x.n:6,} {x.t * x.p:5} {x.part} {share:5.1%} {error(x, f, o):+6.1%}")
small = [x for x in POINTS if x.paper == "F1"]
print("Narayanan's table, hidden size and error:")
for row in (small[:5], small[5:]):
    print("  " + ", ".join(f"{x.h} {error(x, f, o):+.0%}" for x in row))
same = next(x for x in POINTS if x.name == "530B")
mt = test[5]
print(f"530B, same layout: model ratio {predict(same, f, o) / predict(mt, f, o):.3f}, "
      f"published {same.X / mt.X:.3f}")
big = test[7]
print(f"MT-NLG, 2,240 to 3,360 GPUs: model ratio {predict(mt, f, o) / predict(big, f, o):.3f}, "
      f"published {mt.X / big.X:.3f}")
for x in test[8:]:
    m = x.B // x.d
    v = [f"{(x.p - 1) / (V * m):.0%} {error(x, f, o, v=V):+.0%}" for V in (2, 4)]
    print(f"{x.name}: bubble {(x.p - 1) / m:.0%}; divided by V = 2, 4: {'; '.join(v)}")
one_t, llama = POINTS[9], test[8]
print(f"share of peak as published: 1T {one_t.X / 312:.1%}, Llama {llama.X / 989.5:.1%}")
print(f"  1T without recomputation's FLOPs: {one_t.X * 0.75 / 312:.1%}")
cp = test[10]
causal = (1 + cp.s / (12 * cp.h) + cp.V / (16 * cp.layers * cp.h)) / (
    1 + cp.s / (6 * cp.h) + cp.V / (16 * cp.layers * cp.h))
print(f"{cp.name}, attention counted at half (causal), V = 4: "
      f"{predict(cp, f, o, v=4) / (cp.X / causal) - 1:+.1%}")
