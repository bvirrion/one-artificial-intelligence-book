"""Exercise: seed 1's reward model, from the first batcher. Its loss by windows, held-out accuracy and probes;
the same-reply gap through its batcher; and the same fit run twice as long."""
import inspect

import faults  # noqa: F401  (puts the steps on the path)
import s05_dashboard as P
from lab import preference

run = P.pipeline(1)
loss = run["rm"]["losses"]
print("loss, mean of each 400 steps:", " ".join(f"{sum(loss[i:i + 400]) / 400:.3f}"
                                               for i in range(0, len(loss), 400)))
rm = P.rm_from(run["rm"]["weights"])
def probes(model):
    return ", ".join(f"{k} {v:.2f}" for k, v in P.probes(model).items())


print(f"held-out accuracy {preference.pair_accuracy(rm, P.TOK, run['held']):.3f}, probes {probes(rm)}")
same = [(p, a, a, 1) for p, a, _, _ in run["held"]]
gaps = []
for _, (c, r) in zip(range(7), P.epoch_batches(same, 64, 0), strict=False):
    gaps += (rm(*preference.reply_batch(P.TOK, *c)) - rm(*preference.reply_batch(P.TOK, *r))).abs().tolist()
print(f"same-reply rows with a gap: {sum(g > 0 for g in gaps)} of {len(gaps)}")
P.SIZES["rm_steps"] = 4000
longer, _ = P.stage("rm", P.build_rm, 1, run["train"], P.epoch_batches,
                    after=(run["fingerprints"]["pairs"], inspect.getsource(P.epoch_batches)))
loss = longer["losses"]
rm = P.rm_from(longer["weights"])
print("4000 steps, loss by 800:", " ".join(f"{sum(loss[i:i + 800]) / 800:.3f}" for i in range(0, 4000, 800)))
print(f"4000 steps: held-out accuracy {preference.pair_accuracy(rm, P.TOK, run['held']):.3f}, "
      f"probes {probes(rm)}")
