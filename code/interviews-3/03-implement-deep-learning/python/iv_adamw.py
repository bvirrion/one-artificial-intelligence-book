from iv_adam import Adam


class AdamW(Adam):
    """Decoupled weight decay: shrink the weights by lr * wd, then take Adam's
    step on the loss gradient alone, which the decay never enters."""

    def __init__(self, params, lr=1e-3, weight_decay=1e-2, **adam):
        super().__init__(params, lr, **adam)
        self.wd = weight_decay

    def step(self, grads):
        for p in self.params:
            p *= 1 - self.lr * self.wd
        super().step(grads)


class AdamL2(Adam):
    """The other way: add wd * p to the gradient, which Adam then rescales."""

    def __init__(self, params, lr=1e-3, weight_decay=1e-2, **adam):
        super().__init__(params, lr, **adam)
        self.wd = weight_decay

    def step(self, grads):
        super().step([g + self.wd * p for p, g in zip(self.params, grads, strict=True)])
