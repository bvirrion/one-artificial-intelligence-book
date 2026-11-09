import functools
import inspect
import json
import sys
from pathlib import Path

CHAPTER_27 = Path(__file__).resolve().parents[2] / "27-the-generalisation-puzzle" / "steps"
sys.path.append(str(CHAPTER_27))

import torch  # noqa: E402
from lab.images import load_fashion  # noqa: E402
from lab.runcache import atomic_json, cache_dir, fingerprint  # noqa: E402
from s01_fit import corrupt  # noqa: E402

CHECKS = (250, 500, 1_000, 2_000, 4_000, 6_000)  # steps at which a run is scored


@functools.cache
def fashion(n=1_000, noise=0.15):
    """n training images at 14x14, labels with a fraction `noise` redrawn, the 10,000 test.
    The noise is drawn once for all 60,000, so a smaller n is the start of a larger one."""
    train_x, train_y, test_x, test_y = load_fashion()
    small = lambda a: torch.nn.functional.avg_pool2d(a, 2).flatten(1)  # noqa: E731
    return small(train_x[:n]), corrupt(train_y, noise)[:n], small(test_x), test_y


def mlp(width, seed):
    torch.manual_seed(seed)
    layers = torch.nn.Linear(196, width), torch.nn.ReLU(), torch.nn.Linear(width, 10)
    return torch.nn.Sequential(*layers)


def params(width):
    return 196 * width + width + width * 10 + 10


def loss_of(out, y, kind):
    """Cross-entropy, or half the squared error to the one-hot target."""
    if kind == "ce":
        return torch.nn.functional.cross_entropy(out, y)
    return 0.5 * ((out - torch.eye(10)[y]) ** 2).sum(1).mean()


def train(width, seed=0, kind="ce", noise=0.15, n=1_000, steps=6_000, lr=1e-3, decay=0.0):
    """Full-batch AdamW (Adam when decay is 0); errors and losses at every step of CHECKS."""
    x, y, test_x, test_y = fashion(n, noise)
    model = mlp(width, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    seen = {}
    for step in range(1, steps + 1):
        loss = loss_of(model(x), y, kind)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKS:
            with torch.no_grad():
                out, test = model(x), model(test_x)
            seen[step] = {"train_error": out.argmax(1).ne(y).float().mean().item(),
                          "train_loss": loss_of(out, y, kind).item(),
                          "test_error": test.argmax(1).ne(test_y).float().mean().item(),
                          "test_loss": loss_of(test, test_y, kind).item()}
    return seen


def run(width, **config):
    """train(), in the lab cache under the source of the code it runs and its settings."""
    code = "".join(inspect.getsource(f) for f in (fashion, mlp, loss_of, train, corrupt))
    settings = inspect.signature(train).bind(width, **config)
    settings.apply_defaults()
    key = fingerprint(code, sorted(settings.arguments.items()))
    path = cache_dir() / f"dl30-mlp-{key}.json"
    if not path.exists():
        atomic_json(train(width, **config), path)
    return {int(step): row for step, row in json.loads(path.read_text()).items()}


if __name__ == "__main__":
    print("width   parameters   training error   loss    test error   test loss")
    for width in (2, 4, 6, 8, 10, 15, 20, 30, 50, 100, 200, 400):
        end = run(width)[6_000]
        print(f"{width:5d}{params(width):13,d}{end['train_error']:17.3f}"
              f"{end['train_loss']:8.4f}"
              f"{end['test_error']:13.3f}{end['test_loss']:12.3f}")
