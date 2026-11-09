import sys

import torch
from lab.runcache import cached_run
from lab.toylang import translate
from s03_gru import STEPS, GRUTranslator, saved, tensors
from s04_transformer import Transformer


def load(model, name):
    """A stage's trained weights; the stage's script runs first if they are not cached."""
    path = saved(name)
    cached_run(path.stem, [sys.executable, str(STEPS / f"{name}.py")], (".pt",))
    model.load_state_dict(torch.load(path, weights_only=True))  # tensors only: no code runs
    return model.eval()


def cross_attention(model, source, target_in):
    """The transformer's cross-attention weights, (layers, B, heads, target, source)."""
    caught = []

    def keep(module, inputs, output):
        caught.append(output[1])  # MultiHeadAttention returns (output, weights)

    layers = model.decoder.layers
    hooks = [layer.cross_attention.register_forward_hook(keep) for layer in layers]
    with torch.no_grad():
        model(source, target_in)
    for hook in hooks:
        hook.remove()
    return torch.stack(caught)


def show(weights, source, target):
    """Weights in hundredths: a row per target word, a column per source word."""
    print("       " + "".join(f"{w[:5]:>6s}" for w in ["<s>", *source, "</s>"]))
    for word, row in zip([*target, "</s>"], weights, strict=False):
        print(f"{word:>6s} " + "".join(f"{round(100 * v):6d}" for v in row[:len(source) + 2]))


if __name__ == "__main__":
    pair = "a king follows a quick cat because a queen likes a bird".split()
    pair = (pair, translate(pair)[0])
    source, target = tensors([pair])
    gru = load(GRUTranslator(), "s03_gru")
    with torch.no_grad():
        gru(source, target[:, :-1])
    print("GRU with attention")
    show(gru.weights[0].tolist(), *pair)
    transformer = load(Transformer(), "s04_transformer")
    weights = cross_attention(transformer, source, target[:, :-1])
    print("transformer, cross-attention of the second decoder layer, mean of its 4 heads")
    show(weights[1, 0].mean(0).tolist(), *pair)
