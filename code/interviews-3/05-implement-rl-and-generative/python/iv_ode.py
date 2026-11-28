import torch


def integrate(velocity, x1, steps, method="euler"):
    """Solve dx/dt = velocity(x, t) from t = 1 (noise) to t = 0 (data)."""
    x = x1
    for i in range(steps):
        t, t_next = 1.0 - i / steps, 1.0 - (i + 1) / steps  # from the index: ends at 0
        h = t_next - t
        v1 = velocity(x, torch.full((len(x),), t, dtype=torch.float32))
        if method == "euler":
            x = x + h * v1
            continue
        v2 = velocity(x + h * v1, torch.full((len(x),), t_next, dtype=torch.float32))
        x = x + 0.5 * h * (v1 + v2)  # Heun: the average of the slopes at both ends
    return x
