"""The acceptance test, on the filter and on three broken copies of it."""
import numpy as np
from s01_messages import make_messages
from s03_naive_bayes import classify_product, train
from s04_split import pick, split
from s05_numbers import report
from s08_logs import classify_log, score_log
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


def accept(alpha=1.0, logs=True, honest=True):
    messages, labels = make_messages()
    tr, te = split(len(messages))
    te = te if honest else tr
    model = train(pick(messages, tr), pick(labels, tr), alpha)
    classify = classify_log if logs else classify_product
    test_messages, test_labels = pick(messages, te), pick(labels, te)
    r = report(model, test_messages, test_labels, classify)
    words, long_message = 0, []
    for m, label in zip(test_messages, test_labels, strict=True):
        if label == "spam" and words < 500:
            long_message.append(m)
            words += len(m.split())
    vectoriser = CountVectorizer(analyzer=str.split, vocabulary=sorted(model["vocab"]))
    nb = MultinomialNB(alpha=1.0).fit(vectoriser.transform(pick(messages, tr)), pick(labels, tr))
    theirs = nb.predict_joint_log_proba(vectoriser.transform(test_messages))
    ours = np.array([[score_log(model, m)[c] for c in nb.classes_] for m in test_messages])
    return {
        "beats the baseline and catches 80%": r["accuracy"] > test_labels.count("ham") / len(te) and r["caught"] >= 0.8,
        f"flags a {words}-word spam": classify(model, " ".join(long_message)) == "spam",
        "matches scikit-learn to 1e-9": np.abs(theirs - ours).max() < 1e-9,
        "tests only unseen messages": not set(tr) & set(te),
    }


if __name__ == "__main__":
    for name, kwargs in (("the filter", {}), ("no logs", {"logs": False}), ("no smoothing", {"alpha": 0.0}),
                         ("no split", {"honest": False})):
        checks = accept(**kwargs)
        marks = [f"{'pass' if ok else 'FAIL'} {i + 1}" for i, ok in enumerate(checks.values())]
        print(f"{name:>12}: " + "   ".join(marks))
    for i, check in enumerate(accept()):
        print(f"check {i + 1}: {check}")
