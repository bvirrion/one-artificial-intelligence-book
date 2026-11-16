"""Train only the temporal blocks on the frozen image model, against training it all."""
import torch
from lab import videogen
from lab.stepruns import trained


def train(name):
    image = trained(__file__, "frames")["state"] if name in videogen.INFLATED else None
    return videogen.train_video(name, image)


# The training runs: 4 to 8 min a model on one thread, once, then from the cache.
DATA, _ = videogen.moving_squares(64, seed=1)  # held-out clips, (64, 8, 3, 16, 16) in [-1, 1]


def load(name):
    """A trained model of the chapter, from the cache."""
    image = trained(__file__, "frames")["state"] if name in videogen.INFLATED else None
    model = videogen.build(name, image)
    model.load_state_dict(trained(__file__, name)["state"])
    return model.eval()


def report(name, clips):
    err = videogen.track_error(clips)
    q = err.nan_to_num(float("inf")).quantile(torch.tensor([0.25, 0.5, 0.75]))
    print(f"{name:>15}: track error quartiles {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} px; "
          f"{videogen.square_frames(clips).float().mean():4.0%} square frames")


print(f"{'steps':>5} | {'track error (px), share of square frames':^50}")
print(f"{'':>5} | {'from scratch':>15} {'inflated':>15} {'random init':>15}")
curves = [trained(__file__, name)["curve"] for name in ("scratch", "inflated", "random_init")]
for rows in zip(*curves, strict=True):
    cells = " ".join(f"{err:6.2f} {share:5.0%}   " for _, err, share in rows)
    print(f"{rows[0][0]:>5} | {cells}")
