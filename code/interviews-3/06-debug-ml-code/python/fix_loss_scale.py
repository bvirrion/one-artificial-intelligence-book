

def half_grads(w, x, y, scale=2.0 ** 12):
    """Gradient of a float16 model's mean squared error, returned in float32."""
    w = w.detach().half().requires_grad_(True)
    loss = ((x.half() @ w - y.half()) ** 2).mean()
    (loss * scale).backward()  # scaled into float16's range, unscaled in float32
    return w.grad.float() / scale
