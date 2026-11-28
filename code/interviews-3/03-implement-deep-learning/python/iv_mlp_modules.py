import numpy as np


class Linear:
    def __init__(self, m, n, rng):
        self.W = rng.normal(0, np.sqrt(2 / m), (m, n))
        self.b = np.zeros(n)

    def forward(self, x):
        self.x = x  # kept for the backward pass
        return x @ self.W + self.b

    def backward(self, g):
        self.grads = [self.x.T @ g, g.sum(0)]  # in the order of params()
        return g @ self.W.T

    def params(self):
        return [self.W, self.b]


class ReLU:
    grads = []

    def forward(self, x):
        self.on = x > 0
        return x * self.on

    def backward(self, g):
        return g * self.on

    def params(self):
        return []


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g
