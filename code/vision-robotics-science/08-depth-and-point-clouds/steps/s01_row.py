"""A rectified stereo pair: two cameras 0.2 m apart, side by side and facing the same way,
so that a point's two images are on the same row. Block matching along one row of the
floor: disparity, depth f b / d, and the true depth."""
from rooms import camera, render, room
from stereo import disparity, grey

F, B = 140.0, 0.2
scene = room(3, speckle=True)
left, depth = render(scene, camera((160, 120), F), supersample=3)
right, _ = render(scene, camera((160, 120), F, dx=B), supersample=3)
d, _ = disparity(grey(left), grey(right), max_d=24)
print(f"images {left.shape[2]} x {left.shape[1]}, f = {F:.0f} pixels, baseline {B} m")
for u in (30, 60, 90, 120):
    print(f"row 100, column {u}: disparity {d[100, u]:5.2f} pixels,"
          f" depth {F * B / d[100, u]:.3f} m,"
          f" true {depth[100, u]:.3f} m")
