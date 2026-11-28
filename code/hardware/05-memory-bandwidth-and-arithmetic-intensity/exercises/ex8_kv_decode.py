"""Decode with a KV cache on the A100's published FP16 roof: one layer of d = 4,096, full
multi-head attention, batch B, a context of L tokens. Weights are read once per step, each
sequence's keys and values once per step too; attention does about 4 L d FLOPs a sequence."""
from lab.roofline import Roof, intensity

roof = Roof(312e12, 1555e9, "A100, FP16 tensor")
d, ff = 4096, 16384
weights = 4 * d * d + 2 * d * ff  # query, key, value, out and the two feed-forward matrices
for L in (1024, 8192, 32768):
    for B in (1, 64, 256):
        flops = B * (2 * weights + 4 * L * d)
        nbytes = 2 * weights + B * 2 * (2 * L * d)  # 16-bit weights, then B sequences' K and V
        i = intensity(flops, nbytes)
        print(f"L = {L:6,d}, B = {B:3d}: {i:7.1f} FLOP/byte, "
              f"{roof.attainable(i) / roof.peak_flops:6.1%} of peak, "
              f"KV {B * 4 * L * d / nbytes:5.1%} of the bytes")
