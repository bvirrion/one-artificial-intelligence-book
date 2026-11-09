import torch
from lab.toylang import TARGET_WORDS, decode, translate
from s02_split import splits
from s03_gru import GRUTranslator, greedy, tensors
from s05_attention import load
from s06_alignment import hits, share

_, _, compositional = splits()
gru = load(GRUTranslator(), "s03_gru")
source, target = tensors(compositional)
with torch.no_grad():
    gru(source, target[:, :-1])  # up to its first mistake, greedy decoding reads these rows
on_word = hits(gru.weights, compositional)
outputs = [decode(ids, TARGET_WORDS) for ids in greedy(gru, source).tolist()]
right = [out == t for out, (_, t) in zip(outputs, compositional, strict=True)]
for name, value in (("right", True), ("wrong", False)):
    chosen = [h for h, r in zip(on_word, right, strict=True) if r == value]
    print(f"{len(chosen)} {name} translations: largest weight on the right word for"
          f" {share(chosen):.3f} of words")
first = []  # for each wrong translation, the first wrong word and where its weight went
for i, (out, (_, want)) in enumerate(zip(outputs, compositional, strict=True)):
    k = next((k for k, (a, b) in enumerate(zip(out, want, strict=False)) if a != b), None)
    if not right[i] and k is not None:
        first.append((i, k, on_word[i][k]))
looked = sum(hit for _, _, hit in first)
print(f"first wrong word, largest weight on the word it translates: {looked} of {len(first)}")
i, k, _ = next(f for f in first if f[2])
words, alignment = compositional[i][0], translate(compositional[i][0])[1]
print("source:   ", " ".join(words))
print("expected: ", " ".join(compositional[i][1]))
print("produced: ", " ".join(outputs[i]))
print(f"word {k + 1}: wrote {outputs[i][k]!r} for {compositional[i][1][k]!r},"
      f" with {gru.weights[i, k].max():.2f} of its weight on {words[alignment[k]]!r}")
