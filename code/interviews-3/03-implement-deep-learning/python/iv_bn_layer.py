import numpy as np
from iv_batchnorm import BatchNorm1d


class BatchNormLayer(BatchNorm1d):
    """Batch norm with a backward pass: training mode only, since evaluation
    uses fixed statistics and is then an affine map."""

    def forward(self, x):
        out = self(x)
        if self.training:
            mu, var = x.mean(0), x.var(0)
            self.inv = 1.0 / np.sqrt(var + self.eps)
            self.xhat = (x - mu) * self.inv
        return out

    def backward(self, g):
        """The gradient of every row depends on the whole batch, through the
        batch mean and variance: the same projections as layer norm, on axis 0."""
        self.grads = [(g * self.xhat).sum(0), g.sum(0)]
        gx = g * self.gamma
        return self.inv * (gx - gx.mean(0) - self.xhat * (gx * self.xhat).mean(0))

    def params(self):
        return [self.gamma, self.beta]
