"""What we cannot test: the tokens of real clips, counted, against what we trained."""


def tokens(seconds, fps, height, width, time_down, space_down, patch):
    """Tokens after compression by (time_down, space_down) and patches of patch x patch."""
    frames = -(-seconds * fps // time_down)  # ceiling: a partial latent frame still counts
    return frames * (height // space_down // patch) * (width // space_down // patch)


print(f"{'clip':<40} {'tokens':>10} {'joint scores':>13}")
rows = [("this chapter: 8 x 16 x 16, tubelets 2x2x2", 8, 1, 16, 16, 2, 1, 2),
        ("this chapter, latent of 4 x 4 x 4", 8, 1, 16, 16, 2, 4, 1),
        ("5 s, 256 x 256, 24 fps, 4x8x8, 2x2", 5, 24, 256, 256, 4, 8, 2),
        ("1 min, 720p, 24 fps, 4x8x8, 2x2", 60, 24, 720, 1280, 4, 8, 2),
        ("1 min, 720p, 24 fps, 8x8x8, 2x2", 60, 24, 720, 1280, 8, 8, 2),
        ("1 min, 720p, 24 fps, no latent, 16x16", 60, 24, 720, 1280, 1, 1, 16)]
for name, seconds, fps, h, w, td, sd, p in rows:
    n = tokens(seconds, fps, h, w, td, sd, p)
    print(f"{name:<40} {n:>10,} {n * n:>13.2e}")
