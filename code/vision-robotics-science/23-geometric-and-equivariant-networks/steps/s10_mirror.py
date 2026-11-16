"""A label a mirror changes: on which side of the plane through atoms 0, 1 and 2, taken in
that order, the molecule's centre lies. Every molecule appears beside its mirror image,
labelled the other way. The distance network cannot tell the two apart; given a feature
that a mirror turns over, it can."""
import mol3d
import nets3d
import torch


def with_mirrors(n, seed):
    types, pos, _, _ = mol3d.sample(n, seed)
    pos = torch.cat([pos, pos * torch.tensor([-1.0, 1.0, 1.0])])     # mirrored in a plane
    side = nets3d.signed_volume(pos).sum(1)                    # centre above or below
    return torch.cat([types, types]), pos, (side > 0).float()


types, pos, label = with_mirrors(1_000, 0)
test_types, test_pos, test_label = with_mirrors(250, 1)
print(f"{len(label):,} training molecules, {label.mean():.0%} with the centre above")
for mirror in (False, True):
    torch.manual_seed(0)
    net, g = nets3d.DistanceNet(mirror=mirror), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(1000):
        i = torch.randint(0, len(label), (32,), generator=g)
        logit = net(types[i], pos[i])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, label[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logit = net(test_types, test_pos)
        right = ((logit > 0).float() == test_label).float().mean()
        half = len(logit) // 2                          # each molecule, then its mirror
        twins = (logit[:half] - logit[half:]).abs().max()
    print(f"{'with signed volumes' if mirror else 'distances only     '}: test accuracy "
          f"{right:.1%}; mirror pairs' logits differ by up to {twins:.1e}")
