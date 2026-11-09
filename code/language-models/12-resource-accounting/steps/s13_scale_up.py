def gpt2_parameters(layers, d, vocab=50_257, context=1_024, tied=True):
    """GPT-2's shapes: biases on every linear map, two norms per block and one at the end, the head tied or not."""
    block = 2 * 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (4 * d * d + 4 * d) + (4 * d * d + d)
    return vocab * d + context * d + layers * block + 2 * d + (0 if tied else vocab * d)


print("layers     d   paper  repository        counted, tied     counted, untied")
for layers, d, paper, repository in [(12, 768, "117M", "124M"), (24, 1024, "345M", "355M"),
                                     (36, 1280, "762M", "774M"), (48, 1600, "1542M", "1558M")]:
    tied, untied = gpt2_parameters(layers, d), gpt2_parameters(layers, d, tied=False)
    print(f"{layers:6d} {d:5d} {paper:>7s} {repository:>11s} {tied:20,} {untied:19,}")
d, layers = 768, 12
print(f"12 n_layer d^2 for the smallest: {12 * layers * d * d:,}; embeddings {50_257 * d + 1_024 * d:,}")
