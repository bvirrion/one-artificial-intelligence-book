"""The process noise set too small, and too large, by factors of 10: the filter's belief in
its own odometry changes, the world does not."""
from s05_consistency import audit

for scale in (0.01, 0.1, 1.0, 10.0, 100.0):
    cover, mean_nis, high, error = audit(scale)
    print(f"q x {scale:<6g}: rms error {error:.3f} m; cover {cover:5.1%}; "
          f"mean NIS {mean_nis:.2f}, above 3.84: {high:4.1%}")
