"""Exercise 1: parameters of stacks of 3x3 against one large filter, at 64 channels, with the same field."""
for k, depth in ((5, 2), (7, 3), (11, 5)):
    large, small = k * k * 64 * 64, depth * 9 * 64 * 64
    print(f"one {k}x{k}: {large:7d}   {depth} x 3x3: {small:7d}   the large one costs {large / small - 1:+.0%}")
