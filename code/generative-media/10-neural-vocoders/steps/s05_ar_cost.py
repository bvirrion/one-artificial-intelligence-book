"""Sample by sample: one pass of the whole network for every new sample, with each layer's past
inputs kept in a buffer of 2 ** i samples instead of recomputed."""
import time

import numpy as np
import torch
from lab import audio, speech, vocoder
from s03_mulaw import mulaw_decode, mulaw_encode
from s04_tiny_wavenet import LAYERS, RES, load, per_sample


def generate(model, mel, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    conds = model.cond(per_sample(mel, 0, n)[None])[0].chunk(LAYERS)
    buffers = [torch.zeros(RES, 2 ** i) for i in range(LAYERS)]  # zeros: the causal padding
    prev, out, top = int(mulaw_encode(np.zeros(1))[0]), [], []
    with torch.no_grad():
        for t in range(n):
            h, skips = model.embed.weight[prev], 0
            for i, conv in enumerate(model.dilated):
                past = buffers[i][:, t % 2 ** i].clone()  # its input 2 ** i samples ago
                buffers[i][:, t % 2 ** i] = h
                w = conv.weight
                z = w[:, :, 0] @ past + w[:, :, 1] @ h + conv.bias + conds[i][:, t]
                a, b = z.chunk(2)
                gate = torch.tanh(a) * torch.sigmoid(b)
                skips = skips + model.skip[i].weight[:, :, 0] @ gate + model.skip[i].bias
                h = h + model.res[i].weight[:, :, 0] @ gate + model.res[i].bias
            logits = model.out(skips[None, :, None])[0, :, 0]
            prev = int(torch.multinomial(torch.softmax(logits, 0), 1, generator=g))
            out.append(prev)
            top.append(int(logits.argmax()))
    return np.array(out), np.array(top)


if __name__ == "__main__":
    model, _ = load()
    wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
    x = wave.astype(np.float64)
    mel = vocoder.features(x)
    start = time.perf_counter()
    classes, top = generate(model, mel, len(x))
    seconds = time.perf_counter() - start
    with torch.no_grad():  # the same samples through the whole network at once, as in training
        previous = torch.tensor(np.concatenate([mulaw_encode(np.zeros(1)), classes[:-1]]))
        logits = model(previous[None], per_sample(mel, 0, len(x))[None])[0]
    agree = (logits.argmax(0).numpy() == top).mean()
    print(f"{len(x)} samples in {seconds:.1f} s: {1e6 * seconds / len(x):.0f} us a sample,"
          f" real-time factor {seconds / (len(x) / audio.SR):.1f}")
    print(f"run at once, the network picks the same top class for {100 * agree:.1f}% of them")
    y = mulaw_decode(classes)
    sc = audio.spectral_convergence(np.abs(audio.stft(x)), np.abs(audio.stft(y)))
    print(f"spectral convergence {sc:.3f}; log-mel error "
          f"{np.abs(audio.log_mel(x) - audio.log_mel(y)).mean():.2f} nats")
    info = audio.write_wav(audio.sound_path("10-neural-vocoders", "wavenet.wav"), y)
    print(f"wrote wavenet.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
