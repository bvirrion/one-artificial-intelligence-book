"""What the model cannot do, each measured: three objects, a new shape, 32 frames, rotation."""
from s01_spec import NAMES, PALETTE, acceptance, read
from s02_data import WORDS, clips_for
from s04_train import generate, load


def fill(video, colour):
    """How much of its bounding box an object fills in frame 0: square 1, disc about 0.8."""
    frame = video[:, 0].float() / 255
    near = (frame - PALETTE[NAMES.index(colour)][:, None, None]).norm(dim=1)
    out = []
    for mask in near < 0.3:
        rows, cols = mask.nonzero(as_tuple=True)
        if len(rows) >= 2:
            box = (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1)
            out.append(len(rows) / float(box))
    return sum(out) / max(len(out), 1)


if __name__ == "__main__":
    vae, model, scale = load()
    three = ["red square right, blue disc up, yellow square down"] * 64
    video = generate(vae, model, scale, three)
    there = (read(video.float() / 255)[0][:, 0, [0, 2, 3]] >= 2).float().mean(dim=0)
    print("three objects: red, blue, yellow drawn in", [f"{v:.0%}" for v in there.tolist()],
          f"of clips; agreement {acceptance(video, three)['agreement']:.3f}")
    for shape in ("square", "disc", "triangle"):
        words = [f"red {shape} right, blue disc up"] * 64
        video = generate(vae, model, scale, words)
        real = f"{fill(clips_for(words[0], 64, 300), 'red'):.2f}" if shape != "triangle" else "none"
        print(f"red {shape:<8}: fill {fill(video, 'red'):.2f}, real clips {real}")
    words = ["red square right, blue disc up"] * 64
    a, b = (read(generate(vae, model, scale, words, seed=s).float() / 255)[1] for s in (0, 1))
    step = (a[:, 1:, 0] - a[:, :-1, 0]).norm(dim=-1).nanmedian()
    seam = (b[:, 0, 0] - a[:, -1, 0]).norm(dim=-1).nanmedian()
    print(f"32 frames as two clips: red moves {step:.2f} px a frame, and {seam:.2f} px "
          "at the seam")
    missing = [w for w in "red square rotates".split() if w not in WORDS]
    print(f"rotation: {missing} is not one of the {len(WORDS)} words; no caption asks for it")
