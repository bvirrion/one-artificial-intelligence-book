"""Exercise 3: how much the near face is larger than the far face, and the error of the missing divide."""
for d in (1.0, 4.0, 20.0, 100.0):
    near, far = 0.5 / d, 0.5 / (d + 0.5)
    # the best the no-divide picture can do: one scale, 1 / (d + 0.25), for every point
    mid = 0.5 / (d + 0.25)
    print(f"{d:5.0f} m: near / far = {near / far:.3f}; one scale is off by"
          f" {100 * (near / mid - 1):+.1f} % on the near face and {100 * (far / mid - 1):+.1f} % on the far")
