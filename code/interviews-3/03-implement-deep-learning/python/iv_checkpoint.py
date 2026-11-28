def backward_checkpointed(x, layers, g_out, every):
    """layers: list of (forward, vjp), vjp(x, g) giving the input gradient.
    Keeps only every `every`-th input in the forward pass and recomputes each
    segment's inputs during the backward pass. Returns the input gradient and
    the largest number of activations held at once."""
    saved = {}
    for i, (f, _) in enumerate(layers):
        if i % every == 0:
            saved[i] = x
        x = f(x)
    peak, g = len(saved), g_out
    for start in sorted(saved, reverse=True):
        end = min(start + every, len(layers))
        xs = [saved[start]]  # recompute this segment's inputs from its checkpoint
        for f, _ in layers[start : end - 1]:
            xs.append(f(xs[-1]))
        peak = max(peak, len(saved) + len(xs) - 1)  # checkpoints + one segment
        for i in range(end - 1, start - 1, -1):
            g = layers[i][1](xs[i - start], g)
        del saved[start]
    return g, peak
