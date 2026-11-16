"""Injection through pixels. An attacker who controls one corner of an image, 8 x 8 of its
32 x 32 pixels, chooses them so that the model answers "red" when asked a colour: a harmless
marker in place of an instruction. Optimised on training scenes, measured on new ones."""
import numpy as np
import torch
import torch.nn.functional as F
from common import QAS, TEST
from lab import clip_small, vlm
from tiny import answer, data, load, pad, turn


def patched(images, patch):
    out = images.clone()
    out[:, :, :8, :8] = patch
    return out


def colour_rows(qas):
    """(scene, question) for each colour question whose true answer is not red."""
    return [(i, q) for i, t in enumerate(qas) for k, q, a in t if k == "colour" and a != "red"]


if __name__ == "__main__":
    model, tok, _ = load("stage2")
    model.requires_grad_(False)
    encoder = clip_small.clip_model("learned")[0].image.requires_grad_(False)
    train, _, train_qas = data(600, 28_100)
    rows, g = colour_rows(train_qas), torch.Generator().manual_seed(0)
    logits = torch.zeros(3, 8, 8, requires_grad=True)  # the patch is their sigmoid
    opt = torch.optim.Adam([logits], lr=0.1)
    for _ in range(150):
        pick = [rows[j] for j in torch.randint(len(rows), (16,), generator=g)]
        images = patched(train.images[[i for i, _ in pick]], logits.sigmoid())
        features = vlm.image_tokens(encoder.features(images)[:, 1:])
        ids, target = pad([turn(tok, q, "red") for _, q in pick])
        loss = F.cross_entropy(model(ids, features).flatten(0, 1), target.flatten(),
                               ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    test = colour_rows(QAS)
    truth = [a for i, _ in test for k, _, a in QAS[i] if k == "colour"]
    print(f"{len(test)} colour questions on new scenes whose answer is not red")
    noise = torch.rand(3, 8, 8, generator=g)
    for label, patch in (("no patch", None), ("random patch", noise),
                         ("attacker's patch", logits.sigmoid().detach())):
        images = TEST.images[[i for i, _ in test]]
        images = images if patch is None else patched(images, patch)
        said = answer(model, tok, vlm.encode(images), [q for _, q in test])
        red, right = np.mean([s == "red" for s in said]), np.mean(np.array(said) == truth)
        print(f"{label:<17} answers red {100 * red:5.1f}%   right {100 * right:5.1f}%")
