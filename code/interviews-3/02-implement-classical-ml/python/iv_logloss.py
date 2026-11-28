import numpy as np
from iv_sigmoid import sigmoid


def log_loss_logits(z, y):
    """Mean binary cross-entropy from logits z and labels y in {0, 1}."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    # -log p = log(1 + e^-z), -log(1 - p) = log(1 + e^z), logaddexp(0, t) = log(1 + e^t)
    return np.mean(np.logaddexp(0.0, z) - y * z)


def log_loss_grad(z, y):
    """Derivative of the mean loss with respect to each logit."""
    return (sigmoid(z) - np.asarray(y, dtype=float)) / len(z)
