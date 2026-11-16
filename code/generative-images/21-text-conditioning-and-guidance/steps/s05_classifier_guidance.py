import torch
from lab.diffusion import ddpm_sample, q_sample
from lab.genzoo import SmallCNN, train_classifier
from lab.scenes import COLOURS, find_objects, make_scenes
from s04_train import SCHEDULE, trained

RED = list(COLOURS).index("red")


def noisy_reader(n=20000, steps=3000):
    """A colour classifier for one-object scenes, trained on images noised to random steps."""
    scenes, g = make_scenes(n, seed=3, objects=(1,)), torch.Generator().manual_seed(0)
    x0 = scenes.images * 2 - 1
    k = torch.randint(1, SCHEDULE.T + 1, (n,), generator=g)
    xk = q_sample(SCHEDULE, x0, k, torch.randn(x0.shape, generator=g))
    y = torch.tensor([list(COLOURS).index(o[0].colour) for o in scenes.objects])
    return train_classifier(SmallCNN(3, len(COLOURS), size=32), xk, y, steps)


class ClassifierGuided:
    """The unconditional model plus scale times the reader's gradient of log p(red | x_k),
    written as a change of the v prediction: v - scale * sigma * grad / sqrt(alpha_bar)."""

    def __init__(self, model, reader, scale):
        self.model, self.reader, self.scale = model, reader, scale

    def __call__(self, x, t, cond=None):
        k = (t * SCHEDULE.T).round().long()
        ab = SCHEDULE.alpha_bar[k].float().view(-1, 1, 1, 1)
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            log_p = torch.log_softmax(self.reader(xg), 1)[:, RED].sum()
            grad = torch.autograd.grad(log_p, xg)[0]
        v = self.model(x, t, self.model.null_cond(len(x)))
        return v - self.scale * (1 - ab).sqrt() * grad / ab.sqrt()


if __name__ == "__main__":
    model, reader = trained(), noisy_reader()
    for scale in (0.0, 1.0, 3.0, 10.0):
        g = torch.Generator().manual_seed(0)
        x = ddpm_sample(ClassifierGuided(model, reader, scale), SCHEDULE, (200, 3, 32, 32), g,
                        target="v")
        found = [find_objects(((im + 1) / 2).clamp(0, 1)) for im in x]
        red = sum(any(o.colour == "red" for o in f) for f in found) / len(found)
        print(f"scale {scale:4}: {red:.3f} of 200 unconditional samples have a red object")
