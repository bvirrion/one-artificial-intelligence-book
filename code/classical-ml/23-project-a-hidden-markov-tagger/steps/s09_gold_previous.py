from collections import defaultdict

from s02_baseline import DEV, TRAIN, accuracy
from s08_discriminative import HASHER, features
from sklearn.linear_model import LogisticRegression


def with_tag(words, i, prev_tag):
    return features(words, i) + [f"prev_tag={prev_tag}"]


rows = [with_tag([w for w, _ in s], i, s[i - 1][1] if i else "<s>") for s in TRAIN for i in range(len(s))]
model = LogisticRegression(C=10.0, max_iter=300).fit(HASHER.transform(rows), [t for s in TRAIN for _, t in s])


def tag_with_gold(sents):
    """Feeds the true previous tag: possible only when the answers are known."""
    out = []
    for s in sents:
        words = [w for w, _ in s]
        out.append(list(model.predict(HASHER.transform([with_tag(words, i, s[i - 1][1] if i else "<s>")
                                                         for i in range(len(s))]))))
    return out


def tag_greedy(sents):
    """Feeds the tag predicted for the previous word, position by position: what a deployed tagger can do."""
    out = [[] for _ in sents]
    for i in range(max(map(len, sents))):
        live = [k for k, s in enumerate(sents) if len(s) > i]
        X = HASHER.transform([with_tag([w for w, _ in sents[k]], i, out[k][-1] if i else "<s>") for k in live])
        for k, t in zip(live, model.predict(X), strict=True):
            out[k].append(t)
    return out


if __name__ == "__main__":
    tags_of = defaultdict(set)
    for s in TRAIN:
        for w, t in s:
            tags_of[w].add(t)
    for name, tagged in (("previous tag from the answers", tag_with_gold(DEV)),
                         ("previous tag predicted", tag_greedy(DEV))):
        hard = accuracy(tagged, DEV, lambda w: len(tags_of[w]) > 1)
        print(f"{name:30s}: dev accuracy {accuracy(tagged, DEV):.4f}, on words seen with several tags {hard:.4f}")
