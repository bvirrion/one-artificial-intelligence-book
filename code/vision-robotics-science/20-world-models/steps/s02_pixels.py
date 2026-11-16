"""A model in pixels: the next picture from the last two and the torque (cached). Its error
one step ahead, then fed its own pictures for 5, 10 and 20 steps."""
import metrics
import models
import pendpix
import torch

model = models.trained_pixels()
test = pendpix.record(n=20, seed=1)
pics, torques = torch.as_tensor(test["pictures"]), torch.as_tensor(test["torques"])
with torch.no_grad():
    two = pics[:, 10:12]
    for k in range(1, 21):
        nxt = torch.sigmoid(model(two, torques[:, 10 + k]))
        two = torch.stack([two[:, 1], nxt], 1)
        if k in (1, 5, 10, 20):
            true = pics[:, 11 + k]
            sharp, real = metrics.sharpness(nxt), metrics.sharpness(true)
            print(f"{k:2d} steps ahead: error {metrics.error(nxt, true):.4f}, "
                  f"sharpness {sharp:.2f} (true {real:.2f})")
print(f"for scale: a blank picture scores {metrics.error(torch.zeros_like(true), true):.4f}, "
      f"another episode's picture {metrics.error(true.flip(0), true):.4f}")
