"""Exercise 2: sectors a warp request moves, for byte addresses computed by hand (gpusim.coalescing)."""
from lab.gpusim import coalescing

lanes = range(32)
cases = {
    "float, in order":                ([4 * i for i in lanes], 4),
    "float, lanes reversed":          ([4 * (31 - i) for i in lanes], 4),
    "float, all lanes one address":   ([0 for i in lanes], 4),
    "double, in order":               ([8 * i for i in lanes], 8),
    "float4 (16 bytes), in order":    ([16 * i for i in lanes], 16),
    "float, stride 2":                ([8 * i for i in lanes], 4),
    "float, in order, from byte 64":  ([64 + 4 * i for i in lanes], 4),
}
for name, (addresses, size) in cases.items():
    c = coalescing(addresses, size)
    print(f"{name:30s} sectors {c['sectors']:2d}, bytes read by lanes {c['bytes_requested']:3d}, "
          f"moved {c['bytes_moved']:3d}, ratio {c['efficiency']:.2f}")
