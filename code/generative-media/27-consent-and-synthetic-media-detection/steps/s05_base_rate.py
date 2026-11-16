"""The threshold that catches 99 percent of a generator's fakes, and what its flags are worth
when fakes are rare: precision at base rates from one in two to one in 10,000, on the GAN
vocoder it was trained on and on Griffin-Lim, which it never saw."""
import torch
from detect import clips, detector, labelled, scores

if __name__ == "__main__":
    model, _ = detector("gan")
    for name in ("gan", "griffin-lim"):
        x, y = labelled([clips(name, "test")])
        p = scores(model, x)
        threshold = torch.quantile(p[y == 1], 0.01)
        recall = float((p[y == 1] >= threshold).float().mean())
        alarms = int((p[y == 0] >= threshold).sum())
        fpr = max(alarms, 3) / int((y == 0).sum())  # 0 of 200 seen: the rate may be 3 in 200
        print(f"{name}: threshold {threshold:.3f}, recall {100 * recall:.1f}%, false positives"
              f" {alarms} of 200 real clips; rate used {100 * fpr:.1f}%")
        for rate in (1 / 2, 1 / 100, 1 / 1000, 1 / 10000):
            precision = recall * rate / (recall * rate + fpr * (1 - rate))
            print(f"   one fake in {round(1 / rate):>6,}:  precision {100 * precision:6.2f}%")
