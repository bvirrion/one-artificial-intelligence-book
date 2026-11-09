from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128, as in chapter 3
width = model.cfg.head_d  # 32: head h owns columns h*32 to h*32 + 31 of the input to attention.out


def without(heads):
    """Hooks that zero the given (block, head) outputs before each block's output projection; remove them after."""
    hooks = []
    for b, block in enumerate(model.blocks):
        mine = [h for (bb, h) in heads if bb == b]
        if mine:
            def hook(module, args, mine=mine):
                x = args[0].clone()
                for h in mine:
                    x[..., h * width:(h + 1) * width] = 0
                return (x,)
            hooks.append(block.attention.out.register_forward_pre_hook(hook))
    return hooks


def loss_without(heads):
    hooks = without(heads)
    loss = full_loss(model, val)
    for hook in hooks:
        hook.remove()
    return loss


base = full_loss(model, val)
cost = {(b, h): loss_without([(b, h)]) - base for b in range(model.cfg.layers) for h in range(model.cfg.heads)}
print(f"float {base:.4f}; change in loss with one head removed:")
for b in range(model.cfg.layers):
    print(f"  block {b}: " + "  ".join(f"{cost[b, h]:+.4f}" for h in range(model.cfg.heads)))
ranked = sorted(cost, key=cost.get)
for k in (2, 4, 8):
    print(f"the {k} least useful removed together: {loss_without(ranked[:k]) - base:+.4f} "
          f"(sum of their single costs {sum(cost[x] for x in ranked[:k]):+.4f})")
