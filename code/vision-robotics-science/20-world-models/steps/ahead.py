"""A world model's pictures k steps ahead, imagined from one pair of true pictures.

    ahead(world, test, start=10, k=20) -> predicted pictures (n, k, 32, 32), true ones
"""
import torch


def ahead(world, test, start=10, k=20):
    pics, torques = torch.as_tensor(test["pictures"]), torch.as_tensor(test["torques"])
    with torch.no_grad():
        z = world.posterior(pics[:, start:start + 2])[0]
        latents = world.imagine(z, torques[:, start + 1:start + 1 + k])
        n = len(pics)
        out = torch.sigmoid(world.decode(latents.flatten(0, 1))).view(n, k, 32, 32)
    return out.numpy(), pics[:, start + 2:start + 2 + k].numpy()
