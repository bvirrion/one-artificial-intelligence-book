import torch
from s02_split import splits
from s03_gru import GRUTranslator, exact, train
from s04_transformer import Transformer, paper_rate
from s05_attention import load

BAR = 0.95  # the project's acceptance test: 95 % of sentences exact on each test set


def trained(kind, seed):
    """Seed 0 is the stage's cached run; the other seeds train here, with the same recipe."""
    make = GRUTranslator if kind == "GRU" else Transformer
    if seed == 0:
        return load(make(), "s03_gru" if kind == "GRU" else "s04_transformer")
    torch.manual_seed(seed)
    model = make()
    if kind == "GRU":
        train(model, torch.optim.Adam(model.parameters(), lr=3e-3), train_pairs, seed=seed)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, paper_rate)
        train(model, opt, train_pairs, schedule=schedule, smoothing=0.1, clip=None, seed=seed)
    return model.eval()


train_pairs, random_test, compositional = splits()
for kind in ("GRU", "transformer"):
    scores = []
    for seed in (0, 1, 2):
        model = trained(kind, seed)
        scores.append((exact(model, random_test), exact(model, compositional)))
    for name, column in (("random", 0), ("compositional", 1)):
        values = [s[column] for s in scores]
        verdict = "pass" if min(values) >= BAR else "FAIL"
        print(f"{kind:11s} {name:13s}: " + " ".join(f"{v:.3f}" for v in values)
              + f"  mean {sum(values) / 3:.3f}  {verdict}")
