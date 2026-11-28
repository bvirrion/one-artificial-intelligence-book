import numpy as np


class BatchNorm1d:
    """Normalise each feature over the batch while training, and with running
    estimates at evaluation. Matches PyTorch's conventions."""

    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = np.ones(d), np.zeros(d)
        self.running_mean, self.running_var = np.zeros(d), np.ones(d)
        self.momentum, self.eps, self.training = momentum, eps, True

    def __call__(self, x):
        if self.training:
            if len(x) < 2:  # no variance, and the unbiased one divides by zero
                raise ValueError("Expected more than 1 value per channel when training")
            mu, var = x.mean(0), x.var(0)  # biased variance to normalise
            n, m = len(x), self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            # the running variance stores the unbiased estimate
            self.running_var = (1 - m) * self.running_var + m * var * n / (n - 1)
        else:
            mu, var = self.running_mean, self.running_var
        return (x - mu) / np.sqrt(var + self.eps) * self.gamma + self.beta
