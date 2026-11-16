import torch
from lab.diffusion import ddpm_sample, diffusion_loss, guided
from lab.scenes import BACKGROUND, COLOURS, check_caption, make_scenes
from s01_layout import MAP_CHANNELS  # noqa: F401  (puts chapter 21 on the path)
from s04_train import SCHEDULE, trained  # chapter 21
from s07_teal import TEAL, adapt, context, teal_scenes

FIVE = teal_scenes(5, seed=21)  # the five teal images to learn from
ASK = teal_scenes(32, seed=22)[1]  # teal captions to ask for afterwards
OTHERS = [c for c in make_scenes(200, seed=23, objects=(1,)).captions if "cyan" not in c][:32]
PALETTE = {**COLOURS, "teal": TEAL}


def fine_tune(r=4, prior=0.0, prior_set=None, steps=400, word_only=False):
    """LoRA and the new word, trained on FIVE; with prior > 0, plus prior times the loss on
    prior_set, the frozen model's own samples of other captions."""
    model, g = adapt(trained(), r), torch.Generator().manual_seed(0)
    params = [model.text.word.weight] if word_only else \
        [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)  # decay would move every word
    x, cond = FIVE[0] * 2 - 1, context(FIVE[1])
    for _ in range(steps):
        loss = diffusion_loss(model, SCHEDULE, x, g, cond=cond, target="v")
        if prior:
            loss = loss + prior * diffusion_loss(model, SCHEDULE, prior_set[0], g,
                                                 cond=context(prior_set[1]), target="v")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def sample(model, captions, scale=3.0):
    x = ddpm_sample(guided(model, scale), SCHEDULE, (len(captions), 3, 32, 32),
                    torch.Generator().manual_seed(0), cond=context(captions), target="v")
    return ((x + 1) / 2).clamp(0, 1)


def colour(image):
    """The palette colour (teal included) nearest the median of the pixels unlike the
    background, or None for an empty image."""
    drawn = (image - torch.tensor(BACKGROUND).view(3, 1, 1)).norm(dim=0) > 0.25
    if drawn.sum() < 4:
        return None
    median = image[:, drawn].median(dim=1).values
    return min(PALETTE, key=lambda c: float((median - torch.tensor(PALETTE[c])).norm()))


def report(name, model):
    teal = sum(colour(im) == "teal" for im in sample(model, ASK)) / len(ASK)
    others = sample(model, OTHERS)
    leak = sum(colour(im) == "teal" for im in others) / len(OTHERS)
    kept = sum(check_caption(im, c)["colour"] for im, c in zip(others, OTHERS, strict=True))
    print(f"{name:18}: teal asked {teal:.3f} | other colours: teal {leak:.3f},"
          f" right {kept / len(OTHERS):.3f}")


if __name__ == "__main__":
    report("before adapting", adapt(trained()))
    report("LoRA, no prior", fine_tune())
