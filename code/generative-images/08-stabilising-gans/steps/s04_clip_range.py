import torch
from s03_critic import clip, data, report, train_critic, turned


def separation(f, seed=2):
    """P(f(x) > f(y)), x from the ring, y from the turned ring: 0.5 cannot tell them apart."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        fx, fy = f(data(2000, g))[:, 0], f(turned(2000, g))[:, 0]
    above, ties = (fx[:, None] > fy[None]).float(), (fx[:, None] == fy[None]).float()
    return (above.mean() + 0.5 * ties.mean()).item()


if __name__ == "__main__":
    print("    c   E_p f - E_q f   |grad f| max   gap / max   P(f(x) > f(y))")
    for c in (0.001, 0.01, 0.1, 1.0):
        f = train_critic(clip(c))
        gap, _, top, bound = report(f)
        print(f"{c:5.3f} {gap:15.4g} {top:14.4g} {bound:11.3f} {separation(f):16.3f}")
