import torch
from lab.toylang import translate
from s02_split import splits
from s03_gru import GRUTranslator, tensors
from s04_transformer import Transformer
from s05_attention import cross_attention, load


def hits(weights, pairs):
    """Per sentence, for each target word: is its largest weight on the word it comes from?"""
    out = []
    for w, (source, _) in zip(weights, pairs, strict=True):
        alignment = translate(source)[1]
        out.append([w[i].argmax().item() == j + 1 for i, j in enumerate(alignment)])  # <s>: 0
    return out


def share(per_sentence):
    words = [hit for sentence in per_sentence for hit in sentence]
    return sum(words) / len(words)


def all_weights(gru, transformer, pairs):
    """The GRU's weights (B, target, source) and the transformer's (layers, B, heads, ...)."""
    source, target = tensors(pairs)
    with torch.no_grad():
        gru(source, target[:, :-1])  # teacher forcing: the rows follow the true words
    return gru.weights, cross_attention(transformer, source, target[:, :-1])


if __name__ == "__main__":
    _, random_test, compositional = splits()
    gru = load(GRUTranslator(), "s03_gru")
    transformer = load(Transformer(), "s04_transformer")
    rows = {}
    for pairs in (random_test, compositional):
        g, t = all_weights(gru, transformer, pairs)
        rows.setdefault("GRU", []).append(share(hits(g, pairs)))
        for layer in range(t.shape[0]):
            for head in range(t.shape[2]):
                key = f"transformer, layer {layer + 1}, head {head + 1}"
                rows.setdefault(key, []).append(share(hits(t[layer, :, head], pairs)))
    print(f"{'largest weight on the aligned word':36s} {'random':>8s} {'compos.':>8s}")
    for key, (r, c) in rows.items():
        print(f"{key:36s} {r:8.3f} {c:8.3f}")
