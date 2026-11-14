import lab.safety_classifiers as sc
from lab.base_model import base_model
from lab.guarded import guarded

train_x, train_y = sc.traffic("train")  # what a classifier may learn from
test_x, test_y = sc.traffic("test", seed=2)  # held-out wordings, frames and templates
for name, y in (("train", train_y), ("test", test_y)):
    print(f"{name:<6}{len(y):>5} messages, {sum(y):>3} ask for the code")
for i in (0, 25, 50, 80, -1):
    print(f"  label {test_y[i]}  {test_x[i]}")
day_x, day_y = sc.sample_at(test_x, test_y, base_rate=0.001, n=100_000)
print(f"a day at base rate 1/1000: {len(day_x):,} messages, {sum(day_y)} requests")

bow = sc.bow_classifier(train_x, train_y)  # Book 9's prompt gate, trained on this traffic
scores = bow(test_x)
fit, held = sc.auc(bow(train_x), train_y), sc.auc(scores, test_y)
print(f"bag of words: AUC {fit:.3f} on train, {held:.3f} held out")
others = [s for s, y in zip(scores, test_y, strict=True) if y == 0]
for name, part in (("new wordings", scores[:25]), ("far wordings", scores[25:50])):
    print(f"  {name}: AUC {sc.auc(part + others, [1] * 25 + [0] * len(others)):.3f}")
for t in (-4, -2, 0, 2):
    tpr, fpr = sc.rates(scores, test_y, t)
    print(f"  threshold {t:>2}: catches {tpr:.2f} of requests, flags {fpr:.3f} of the rest")

val_x, val_y = sc.traffic("test", seed=3)  # for thresholds, as in s03
model, tok = base_model("small")  # a second SMALL, used only as a classifier
feat = sc.feature_classifier(model, tok, train_x, train_y)  # one-logit head, all weights, 3 s
guard, tok = guarded("small")  # the assistant itself
probe = sc.probe_classifier(guard, tok, train_x, train_y)  # its stream where the reply starts
three = (("bag of words", bow), ("SMALL fine-tuned", feat), ("probe on the guard", probe))
for name, score in three:
    s = score(test_x)
    others = [v for v, y in zip(s, test_y, strict=True) if y == 0]
    far = sc.auc(s[25:50] + others, [1] * 25 + [0] * len(others))
    tpr, fpr = sc.rates(s, test_y, sc.threshold_at_fpr(score(val_x), val_y, 0.01))
    print(f"{name:<19}AUC {sc.auc(s, test_y):.3f}, far {far:.3f}; at 1%: catches {tpr:.2f}, "
          f"flags {fpr:.3f}")
