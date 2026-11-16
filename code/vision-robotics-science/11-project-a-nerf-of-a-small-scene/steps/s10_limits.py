"""What the passing NeRF cannot do: the room after the sphere has moved 30 cm, the room under
a light from the other side, and a view from low down onto the table's underside."""
import numpy as np
import roomnerf as r
from lab import camera as labcamera
from lab.camera import Scene

model = r.trained(high=20, grid=True, steps=15000)
above = r.held_out()["above"][0]


def truth(cam, scene=r.ROOM):
    w, h = cam.size
    rgb, _ = r.cast_room(*cam.rays(2), scene)
    return rgb.reshape(h, 2, w, 2, 3).mean((1, 3)).transpose(2, 0, 1)


def score(cam, image):
    return r.psnr(r.render(model, cam, model.grid), image)


(x, y, z), radius, colour, shine = r.SPHERE
moved = Scene(spheres=[((x + 0.3, y, z), radius, colour, shine)], boxes=r.ROOM.boxes,
              floor=False)
print(f"the room as trained, from above:   {score(above, truth(above)):5.1f} dB")
print(f"the sphere moved 30 cm, from above: {score(above, truth(above, moved)):5.1f} dB")
light = labcamera.LIGHT.copy()
labcamera.LIGHT = r.LIGHT = np.array([-light[0], -light[1], light[2]])
print(f"lit from the other side, above:     {score(above, truth(above)):5.1f} dB")
labcamera.LIGHT = r.LIGHT = light
low = r.cameras(1, lift=-0.4)[0]                       # 0.2 m up, looking up at the table
print(f"from 0.2 m up, under the table:     {score(low, truth(low)):5.1f} dB")
