from w2s import WEAK_PIXELS, Y, split, student, weak

_, b, test = split(0)
labels, weak_acc, _ = weak(0)
print(f"weak supervisor, logistic regression on pixels {sorted(WEAK_PIXELS.tolist())}")
print(f"  its labels for the student's 800 images: right {(labels == Y[b]).mean():.3f}")
print(f"  its test accuracy:                        {weak_acc:.3f}")
ceiling = (student(0, Y[b]) == Y[test]).mean()  # the strong student on the true labels
print(f"strong student on the true labels, test:    {ceiling:.3f}")
