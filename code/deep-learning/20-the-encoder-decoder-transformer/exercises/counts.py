"""Exercise 1: the parameters of an encoder layer and a decoder layer, by formula and by module."""
from tf_steps import load
from torch import nn

names = load("s07_decoder_layer", "\ndef count(module):")


def count(module):
    return sum(p.numel() for p in module.parameters())


def attention(d):
    return 4 * d * d + 4 * d


def feed_forward(d, d_ff):
    return 2 * d * d_ff + d_ff + d


for d, heads, d_ff in ((32, 4, 128), (512, 8, 2048)):
    encoder = attention(d) + feed_forward(d, d_ff) + 2 * 2 * d
    decoder = 2 * attention(d) + feed_forward(d, d_ff) + 3 * 2 * d
    ours = count(names["EncoderLayer"](d, heads, d_ff)), count(names["DecoderLayer"](d, heads, d_ff))
    print(f"d {d:3d}, d_ff {d_ff:4d}: encoder layer {encoder} (module {ours[0]}),"
          f" decoder layer {decoder} (module {ours[1]})")
library = nn.Transformer(batch_first=True)
body = count(library)
vocabulary = 37_000 * 512  # one table, shared by both embeddings and the output layer (section 3.4)
print(f"nn.Transformer at the paper's size: {body}; with a shared table of 37,000 words: {body + vocabulary}")
