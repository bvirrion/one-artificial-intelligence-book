import torch


def dqn_targets(target_net, r, s2, terminated, gamma):
    """y = r + gamma (1 - terminated) max_a Q_target(s2, a), with no graph."""
    with torch.no_grad():
        best = target_net(s2).max(1).values
    return r + gamma * (1.0 - terminated) * best


def dqn_loss(online, target_net, s, a, r, s2, terminated, gamma):
    q = online(s).gather(1, a[:, None])[:, 0]
    return torch.nn.functional.smooth_l1_loss(q, dqn_targets(target_net, r, s2,
                                                             terminated, gamma))


@torch.no_grad()
def polyak(target_net, online, tau):
    """target <- (1 - tau) target + tau online, parameter by parameter."""
    for pt, po in zip(target_net.parameters(), online.parameters(), strict=True):
        pt.lerp_(po, tau)
