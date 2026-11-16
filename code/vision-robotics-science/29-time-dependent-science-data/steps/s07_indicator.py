"""Informative gaps: 4,000 generated series of 48 hours, each labelled by whether its hidden
level stayed high for 6 hours or more; readings go missing more often when the level is
high. A recurrent network on mean-imputed readings, on forward-filled readings with the
missingness indicator and the hours since the last reading, and on the indicator alone."""
import numpy as np
import signals
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

_, train, y = signals.episodes(np.random.default_rng(7), 4000)
_, test, y_test = signals.episodes(np.random.default_rng(8), 2000)
gone = np.isnan(train)
print(f"label 1: {y.mean():.0%} of series; missing {gone[y == 1].mean():.0%} of hours there, "
      f"{gone[y == 0].mean():.0%} elsewhere")
for name, how, cols in (("mean-imputed", "mean", [0]),
                        ("with indicator", "indicator", [0, 1, 2]),
                        ("indicator alone", "indicator", [1])):
    torch.manual_seed(0)
    x = torch.tensor(signals.inputs(train, how)[..., cols], dtype=torch.float32)
    x_test = torch.tensor(signals.inputs(test, how)[..., cols], dtype=torch.float32)
    gru, head = torch.nn.GRU(len(cols), 32, batch_first=True), torch.nn.Linear(32, 1)
    opt = torch.optim.Adam([*gru.parameters(), *head.parameters()], 3e-3)
    for _ in range(1500):
        i = torch.randint(0, len(x), (64,))
        loss = F.binary_cross_entropy_with_logits(head(gru(x[i])[0][:, -1]).squeeze(-1),
                                                  torch.tensor(y)[i].float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        score = head(gru(x_test)[0][:, -1]).squeeze(-1).numpy()
    print(f"{name:15s}: test AUC {roc_auc_score(y_test, score):.3f}")
