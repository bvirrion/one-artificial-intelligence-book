

def half_grads(w, x, y):
    """Gradient of a float16 model's mean squared error, returned in float32."""
    w = w.detach().half().requires_grad_(True)
    loss = ((x.half() @ w - y.half()) ** 2).mean()
    loss.backward()
    return w.grad.float()
