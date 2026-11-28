"""Matrix-multiply FLOPs of one head's forward and backward, T = 4,096, d = 64: the standard
backward reads the stored P; FlashAttention's recomputes S = Q K^T first. Each product of an
a x b by a b x c matrix costs 2abc FLOPs."""
T, d = 4096, 64
mm = 2 * T * T * d                       # one T x T by T x d product, or T x d by d x T
forward = 2 * mm                         # S = Q K^T, O = P V
standard_bwd = 4 * mm                    # dV = P^T dO, dP = dO V^T, dQ = dS K, dK = dS^T Q
flash_bwd = standard_bwd + mm            # and S recomputed
for name, bwd in (("standard", standard_bwd), ("flash", flash_bwd)):
    print(f"{name:8s}: forward {forward / 1e9:5.2f} GFLOP, backward {bwd / 1e9:5.2f},"
          f" step {(forward + bwd) / 1e9:5.2f}")
print(f"extra FLOPs for the recomputation: {flash_bwd / standard_bwd - 1:.0%} of the backward,"
      f" {(forward + flash_bwd) / (forward + standard_bwd) - 1:.1%} of the step")
