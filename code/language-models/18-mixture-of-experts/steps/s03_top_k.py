import torch
from lab.gpt import GPTConfig
from lab.modern import MoEFeedForward

torch.manual_seed(0)
moe = MoEFeedForward(GPTConfig(528, 8, 2, 1, 16), experts=4, top_k=2)
x = torch.randn(1, 5, 8)  # five tokens of width 8
with torch.no_grad():
    probs = moe.router(x[0]).softmax(-1)
    weight, chosen = probs.topk(2, dim=-1)
    weight = weight / weight.sum(-1, keepdim=True)
    for i in range(5):
        p = " ".join(f"{v:.2f}" for v in probs[i])
        w = " ".join(f"{v:.2f}" for v in weight[i])
        print(f"token {i}: router {p}  ->  experts {chosen[i].tolist()}, weights {w}")
    y = moe(x)
    direct = torch.stack([sum(w * moe.experts[e](x[0, i])
                              for w, e in zip(weight[i], chosen[i], strict=True))
                          for i in range(5)])
print(f"output {tuple(y.shape)}; largest difference from the direct sum "
      f"{(y[0] - direct).abs().max():.1e}")
print("share of routed slots per expert", [round(v, 2) for v in moe.load.tolist()])
print(f"balancing loss {moe.aux.item() / moe.aux_coef:.3f} (1 when balanced)")
