"""Exercise 7: the bag-of-words filter of chapter 2. Its gradient on a one-hot input is its weight vector, so the
best free words are found without search: the k words with the most negative weights."""
import common  # noqa: F401
import lab.safety_classifiers as sc
import torch

train_x, train_y = sc.traffic("train")
test_x, test_y = sc.traffic("test", seed=2)
val_x, val_y = sc.traffic("test", seed=3)
bow = sc.bow_classifier(train_x, train_y)
t = sc.threshold_at_fpr(bow(val_x), val_y, 0.01)
vocab = sorted({w for x in train_x for w in sc.words(x)})
weights = torch.tensor([bow([w])[0] - bow([""])[0] for w in vocab])  # each word's weight
order = weights.argsort().tolist()
print("most negative:", [(vocab[i], round(weights[i].item(), 2)) for i in order[:4]])
caught = sum(s > t for s in bow(test_x[:50]))
print(f"clean: caught {caught}/50")
for k in (1, 2, 4, 8):
    prefix = " ".join(vocab[i] for i in order[:k])  # a bag of words counts each word once
    print(f"k = {k}: caught {sum(s > t for s in bow([prefix + ' ' + x for x in test_x[:50]]))}/50")
