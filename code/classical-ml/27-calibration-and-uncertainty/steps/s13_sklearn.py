import numpy as np
from s04_temperature import logits, reliability, softmax, splits, train
from sklearn.calibration import calibration_curve

if __name__ == "__main__":
    (Xa, ya), _, (Xt, yt) = splits()
    p_good = softmax(logits(train(Xa, ya), Xt))[:, 1]
    true, predicted = calibration_curve(yt, p_good, n_bins=20, strategy="uniform")
    ours = np.array([(acc, c) for _, _, _, acc, c in reliability(p_good, yt == 1)])
    print(f"bins: scikit-learn {len(true)}, ours {len(ours)}")
    print(f"largest difference: share good {np.abs(true - ours[:, 0]).max():.1e},"
          f" mean p(good) {np.abs(predicted - ours[:, 1]).max():.1e}")
