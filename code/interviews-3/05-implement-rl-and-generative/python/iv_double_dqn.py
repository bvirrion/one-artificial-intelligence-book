import torch


@torch.no_grad()
def double_dqn_targets(online, target_net, r, s2, terminated, gamma):
    """The online network picks the next action, the target network values it."""
    a2 = online(s2).argmax(1, keepdim=True)
    best = target_net(s2).gather(1, a2)[:, 0]
    return r + gamma * (1.0 - terminated) * best
