"""The published points and their split, printed before any prediction: the paper's ledger
row, the part, the layout, the GPUs, the throughput, and how the paper counts its FLOPs."""
from points import dev, test

for name, group in (("development", dev), ("test", test)):
    print(f"{name} set, {len(group)} points (TFLOP/s a GPU; recomputation counted?):")
    for x in group:
        print(f"  {x.name:21} {x.paper} {x.part} t{x.t} p{x.p:<2} d{x.d:<3} cp{x.cp:<2} "
              f"{x.n:6,} GPUs {x.X:4.0f} {'yes' if x.recompute else 'no'}")
