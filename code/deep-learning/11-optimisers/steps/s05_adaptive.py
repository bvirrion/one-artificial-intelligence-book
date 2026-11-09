import torch

KAPPA = 50.0
curvature = torch.tensor([1.0, KAPPA])


def run(rule, lr, steps=200):
    p, state, t = torch.tensor([10.0, 1.0]), {"sum": torch.zeros(2), "sq": torch.zeros(2), "m": torch.zeros(2)}, 0
    for t in range(1, steps + 1):
        g = curvature * p
        if rule == "AdaGrad":
            state["sum"] += g**2
            p = p - lr * g / (state["sum"].sqrt() + 1e-8)
        elif rule == "RMSProp":
            state["sq"] = 0.9 * state["sq"] + 0.1 * g**2
            p = p - lr * g / (state["sq"].sqrt() + 1e-8)
        else:
            state["m"] = 0.9 * state["m"] + 0.1 * g
            state["sq"] = 0.999 * state["sq"] + 0.001 * g**2
            m_hat, v_hat = state["m"] / (1 - 0.9**t), state["sq"] / (1 - 0.999**t)
            p = p - lr * m_hat / (v_hat.sqrt() + 1e-8)
    return p


for rule, lr in (("AdaGrad", 1.0), ("RMSProp", 0.1), ("Adam", 0.1)):
    p = run(rule, lr)
    print(f"{rule:8s} lr {lr}: after 200 steps x {p[0].item():8.4f}  y {p[1].item():8.4f}")
