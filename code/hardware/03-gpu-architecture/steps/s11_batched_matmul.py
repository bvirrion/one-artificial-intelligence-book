"""One learner step of a small DQN network (4 -> 64 -> 64 -> 2) on a batch of B states: FLOPs
and bytes counted by hand, and what the A100's published peaks make of them."""
LAYERS = [(4, 64), (64, 64), (64, 2)]
PEAK_FP32, BANDWIDTH = 19.5e12, 1555e9          # A100 data sheet: FLOP/s, bytes/s


def learner_step(B):
    weights = sum(i * o + o for i, o in LAYERS)                 # parameters, biases included
    macs = sum(B * i * o for i, o in LAYERS)                    # forward multiply-adds
    flops = 3 * 2 * macs                                        # backward: twice the forward
    activations = sum(B * o for _, o in LAYERS) + B * LAYERS[0][0]
    data = 4 * (3 * weights + 2 * activations)                  # weights read twice, gradients
    return weights, flops, data                                 # written; activations both ways


print("batch        FLOPs     bytes  FLOP/byte  at peak FLOP/s  at peak bandwidth")
for B in (1, 32, 256, 4096):
    weights, flops, data = learner_step(B)
    print(f"{B:5d} {flops:12,d} {data:9,d} {flops / data:10.1f} "
          f"{flops / PEAK_FP32 * 1e9:12.1f} ns {data / BANDWIDTH * 1e9:15.1f} ns")
print(f"{weights:,} parameters; {3 * len(LAYERS)} matrix products, a launch each at least")
