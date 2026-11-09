a, b, c = 0.9, 1.0, 1.0
u = [1.0] + [0.0] * 63  # one input at t = 0, then nothing
h, y = 0.0, []
for u_t in u:
    h = a * h + b * u_t  # the state: everything the layer keeps
    y.append(c * h)
print("y_t for t = 0..7:", " ".join(f"{v:.3f}" for v in y[:8]))
print(f"y_63 = {y[63]:.5f}, and a**63 = {a**63:.5f}")
step = [1.0] * 64  # the same input at every step
h, total = 0.0, []
for u_t in step:
    h = a * h + b * u_t
    total.append(c * h)
limit = b * c / (1 - a)
print(f"constant input: y_63 = {total[63]:.4f}, against b c / (1 - a) = {limit:.4f}")
