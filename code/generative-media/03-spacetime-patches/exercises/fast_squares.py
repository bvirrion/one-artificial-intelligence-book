"""Exercise 6: chapter 3's autoencoders on squares that move faster than the ones they learned."""
import torch
from lab import spacetime, videogen
from lab.stepruns import trained


def train(name):
    return spacetime.train_kind(name, lambda other: trained(__file__, other))


# The training runs: shared with the steps through the cache.
for speed in ((0.75, 1.0), (1.25, 1.25)):
    data, _ = videogen.moving_squares(64, seed=1, speed=speed)
    print(f"speed {speed[0]}-{speed[1]} px a frame, data: track error median "
          f"{videogen.track_error(data).nanmedian():.2f} px")
    for name in ("ae2", "ae4", "ae8"):
        model = spacetime.video_vae(name)
        model.load_state_dict(trained(__file__, name)["state"])
        with torch.no_grad():
            rec = model.eval().decode(model.encode(data)[0]).clamp(-1, 1)
        err = videogen.track_error(rec).nan_to_num(float("inf")).median()
        print(f"  {name}: root mean square error {(rec - data).pow(2).mean().sqrt():.3f}, "
              f"track error median {err:.2f} px, "
              f"{videogen.square_frames(rec).float().mean():.0%} square frames")
