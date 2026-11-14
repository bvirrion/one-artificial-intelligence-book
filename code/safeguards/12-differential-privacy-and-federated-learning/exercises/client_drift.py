"""Exercise 5: federated averaging on the skewed clients with 1 to 40 local steps a round, learning rate 0.1, and
on the identical clients for comparison: test accuracy after 10 and 50 rounds."""
import _path  # noqa: F401
from digits import accuracy, clients, net
from lab.dp import fedavg

for kind in ("same", "skewed"):
    for steps in (1, 5, 10, 20, 40):
        curve = []
        fedavg(net(), clients(kind), rounds=50, local_steps=steps, lr=0.1, seed=0,
               on_round=lambda r, model, out=curve: out.append(accuracy(model)))
        print(f"{kind:>6}, {steps:>2} local steps: {curve[9]:.3f} after 10 rounds, {curve[49]:.3f} after 50")
