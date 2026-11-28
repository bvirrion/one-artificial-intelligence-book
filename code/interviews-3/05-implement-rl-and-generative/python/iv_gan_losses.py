import torch.nn.functional as F


def d_loss(real_logits, fake_logits):
    """-log D(x) - log(1 - D(G(z))), with D = sigmoid(logit), stable."""
    return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()


def g_loss(fake_logits):
    """Non-saturating: -log D(G(z))."""
    return F.softplus(-fake_logits).mean()


def g_loss_saturating(fake_logits):
    """log(1 - D(G(z))): the minimax form, flat where D rejects the fakes."""
    return -F.softplus(fake_logits).mean()
