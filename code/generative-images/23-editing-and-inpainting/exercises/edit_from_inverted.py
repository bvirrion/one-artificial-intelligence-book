"""Edit by inversion: invert under the old caption at scale 1, sample the inverted noise under
the edited caption at scales 1 and 3; against SDEdit at strength 0.5, on the same 32 scenes."""
import _path  # noqa: F401
from lab.diffusion import ddim_sample, guided
from lab.scenes import check_caption
from s01_partial import SCENES, SCHEDULE, captions_to_context, regenerate, trained
from s02_sdedit import outside, recolour
from s04_invert import SOME, invert_and_rebuild

captions, _ = recolour(SCENES)
keep, original = outside(SCENES)[:SOME], SCENES.images[:SOME]


def show(name, images):
    rows = [check_caption(im, c) for im, c in zip(images, captions[:SOME], strict=True)]
    changed = ((images - original).abs() * keep).sum() / (3 * keep.sum())
    print(f"{name}: new colour {sum(r['colour'] for r in rows) / SOME:.3f}, caption"
          f" {sum(r['all'] for r in rows) / SOME:.3f}, change outside {changed:.3f}")


noise, _ = invert_and_rebuild(50)
for scale in (1.0, 3.0):
    x = ddim_sample(guided(trained(), scale), SCHEDULE, noise.shape, None, steps=50,
                    cond=captions_to_context(captions[:SOME]), target="v", x_T=noise)
    show(f"inverted, edited at {scale}", ((x + 1) / 2).clamp(0, 1))
show("SDEdit at 0.5       ", regenerate(SCENES.images, captions, 50)[:SOME])
