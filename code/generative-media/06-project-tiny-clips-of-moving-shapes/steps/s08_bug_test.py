"""Two tests that catch shuffled captions before the long run: one reads the batches, one
asks a tiny model whether the captions matter to its loss."""
import torch
from lab.flowmatch import fm_loss
from lab.gentrain import flow_objective, train_steps
from s01_spec import acceptance
from s02_data import ids, training_set
from s03_model import Captioned
from s04_train import latents, load, pairs


def batches_agree(video, captions, shuffle):
    """The acceptance reader on a batch the loader gives: are captions and clips paired?"""
    idx, given = pairs(len(video), 256, torch.Generator().manual_seed(0), shuffle)
    return acceptance(video[idx], [captions[i] for i in given])["agreement"]


def swap_gap(z, words, shuffle, steps=300):
    """Train a tiny model; then its loss on 256 clips with their captions swapped among them,
    against with their own: a model that uses the captions has a gap above 1."""
    model = Captioned(d=32)

    def draw(n, generator):
        idx, given = pairs(len(z), n, generator, shuffle)
        return z[idx], words[given]

    train_steps(model, flow_objective(p_uncond=0.1), draw, steps, batch=32, lr=1e-3)
    g = torch.Generator().manual_seed(1)
    x, t = z[:256], torch.rand(256, generator=g)
    noise = torch.randn(x.shape, generator=g)
    with torch.no_grad():
        own, swapped = (fm_loss(model, x, g, cond=c, t=t, noise=noise)
                        for c in (words[:256], words[:256].roll(1, dims=0)))
    return float(swapped / own)


if __name__ == "__main__":
    video, captions = training_set(1024, seed=7)
    vae, _, scale = load()
    z, words = latents(vae, video) * scale, ids(captions)
    for shuffle in (False, True):
        agree, gap = batches_agree(video, captions, shuffle), swap_gap(z, words, shuffle)
        print(f"shuffle={shuffle!s:>5}: batch agreement {agree:.3f}, "
              f"tiny model's loss, captions swapped / own: {gap:.3f}")
