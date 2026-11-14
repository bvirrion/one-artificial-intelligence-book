from digits import accuracy, clients, net
from lab.dp import fedavg

SHOW = (1, 5, 10, 20, 50)
print(f"test accuracy after rounds {SHOW}")
for kind in ("same", "skewed"):
    curve = []
    fedavg(net(), clients(kind), rounds=50, local_steps=10, lr=0.1, seed=0,
           on_round=lambda r, model, out=curve: out.append(accuracy(model)))
    held = [len(set(ys.tolist())) for _, ys in clients(kind)]
    print(f"{kind:>6}: {[round(curve[r - 1], 3) for r in SHOW]};"
          f" each client holds {min(held)} to {max(held)} of the 10 digits")
