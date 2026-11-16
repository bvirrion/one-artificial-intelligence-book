"""The detector trained on the GAN vocoder's fakes, tested on 200 new sentences of each kind:
AUC, and the recall and false-positive rate at a threshold of 0.5."""
from detect import clips, detector, labelled, scores
from sklearn.metrics import roc_auc_score

if __name__ == "__main__":
    model, run = detector("gan")
    print(f"trained on the GAN vocoder's clips in {run['seconds'] / 60:.1f} min")
    x, y = labelled([clips("gan", "test")])
    p = scores(model, x)
    recall = float((p[y == 1] > 0.5).float().mean())
    false_alarms = float((p[y == 0] > 0.5).float().mean())
    print(f"AUC {roc_auc_score(y.numpy(), p.numpy()):.3f}  recall {100 * recall:.1f}%"
          f"  false positives {100 * false_alarms:.1f}%")
