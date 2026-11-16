from s01_acceptance import classes, measure, reference, verdict
from s03_points import points
from s04_images import images
from s05_planted import SCHEDULES

NAMES = ("T-shirt", "trouser", "pullover", "dress", "coat",
         "sandal", "shirt", "sneaker", "bag", "boot")


def unit(saved):
    """A run's samples back in [0, 1]."""
    return ((saved["samples"] + 1) / 2).clamp(0, 1)


def summary(x, ref):
    gap = classes(x) - classes(ref)
    worst = gap.abs().argmax()
    return (f"mean pixel {x.mean():.4f} against {ref.mean():.4f}; class gap "
            f"{gap.abs().sum() / 2:.3f}, worst {NAMES[worst]} {gap[worst]:+.3f}")


if __name__ == "__main__":
    ref, (_, saved) = reference(), images()
    x = unit(saved)
    print(f"last 500 steps: loss {sum(saved['losses'][-500:]) / 500:.4f}")
    print("copied schedule:", summary(x, ref))
    print("share of samples brighter than the mean test image:",
          f"{(x.mean((1, 2, 3)) > ref.mean()).float().mean():.3f}; test images",
          f"{(ref.mean((1, 2, 3)) > ref.mean()).float().mean():.3f}")
    snr = SCHEDULES["copied, used at 100"].snr()[-1]
    scores = measure(snr, points()[1]["samples"], x, ref)
    line, passed = verdict(scores)
    print(f"acceptance: {'ACCEPT' if passed else 'REJECT'}\n  {line}")
