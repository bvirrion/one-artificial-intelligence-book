"""Exercise 6: each subnet of the supernet fine-tuned alone for 100 steps from the shared weights, then ranked again
against the subnets trained alone."""
import copy
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s09_rank_collapse.py").read_text(encoding="utf8")
exec(source[: source.index("\nnet = train_supernet()")])  # forward, train_supernet, corpus, and the imports

net = train_supernet()  # noqa: F821
alone = trained([GPTConfig(528, 64, 2, n, BLOCK, h // 64) for n, h in SUBNETS], budget=1.0)  # noqa: F821
tuned = {}
for layers, hidden in SUBNETS:  # noqa: F821
    sub = copy.deepcopy(net)
    opt = torch.optim.AdamW(decay_groups(sub, 0.01), lr=LR / 10)  # noqa: F821
    g = torch.Generator().manual_seed(7)  # noqa: F821
    for _ in range(100):
        x, y = batch(corpus.train, BLOCK, BATCH, g)  # noqa: F821
        loss = F.cross_entropy(forward(sub, x, layers, hidden).flatten(0, 1), y.flatten())  # noqa: F821
        opt.zero_grad()
        loss.backward()
        opt.step()
    tuned[layers, hidden] = validation_loss(lambda ids, s=sub, n=layers, h=hidden: forward(s, ids, n, h),  # noqa: F821
                                            corpus.val)  # noqa: F821
a, b = [tuned[s] for s in SUBNETS], [r["loss"] for r in alone]  # noqa: F821
print("layers  hidden  fine-tuned  alone")
for s, x, y in zip(SUBNETS, a, b, strict=True):  # noqa: F821
    print(f"{s[0]:6}  {s[1]:6}  {x:10.4f}  {y:.4f}")
print(f"Spearman {spearmanr(a, b).statistic:.3f}")  # noqa: F821
