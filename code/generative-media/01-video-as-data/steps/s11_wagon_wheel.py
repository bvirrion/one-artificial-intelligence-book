"""A cross turning three times a second, filmed at three frame rates."""
import numpy as np

SIZE, TURNS_PER_SECOND = 32, 3.0


def cross(angle_deg, size=SIZE, arm=12.0, width=2.0):
    """A white cross of four arms centred in the frame, turned by angle_deg."""
    row, col = np.mgrid[0:size, 0:size] + 0.5 - size / 2
    a = np.radians(angle_deg)
    along, across = col * np.cos(a) + row * np.sin(a), -col * np.sin(a) + row * np.cos(a)
    arms = ((abs(across) <= width) & (abs(along) <= arm)) | \
        ((abs(along) <= width) & (abs(across) <= arm))
    return arms.astype(np.float32)


def apparent_step(frame1):
    """The turn from the cross at 0 degrees that best explains frame1, in -45..+44."""
    steps = sorted(range(-45, 45), key=abs)  # on a tie, the smaller turn
    errors = [np.abs(cross(s) - frame1).sum() for s in steps]
    return steps[int(np.argmin(errors))]


for fps in (60, 20, 12):
    true_step = 360 * TURNS_PER_SECOND / fps  # degrees per frame
    seen = apparent_step(cross(true_step))  # frame 0 is the cross at 0 degrees
    print(f"{fps:2d} frames a second: true turn {true_step:5.1f} deg a frame, "
          f"seen {seen:+3d} deg -> {seen * fps / 360:+.1f} turns a second")
