class SGDMomentum:
    """PyTorch's SGD: buf = mu * buf + g (buf = g at the first step);
    the step is g + mu * buf with Nesterov, buf without."""

    def __init__(self, params, lr, momentum=0.9, nesterov=False, weight_decay=0.0):
        self.params, self.lr, self.mu = params, lr, momentum
        self.nesterov, self.wd = nesterov, weight_decay
        self.buf = [None] * len(params)

    def step(self, grads):
        for i, (p, g) in enumerate(zip(self.params, grads, strict=True)):
            g = g + self.wd * p  # L2 folded into the gradient, as SGD does
            self.buf[i] = g.copy() if self.buf[i] is None else self.mu * self.buf[i] + g
            d = g + self.mu * self.buf[i] if self.nesterov else self.buf[i]
            p -= self.lr * d  # in place: the caller's arrays are the parameters
