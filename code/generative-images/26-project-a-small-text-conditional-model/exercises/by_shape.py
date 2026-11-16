"""The shape claim by the shape asked, one-object captions: samples against rebuilt scenes."""
import _path  # noqa: F401
from lab.scenes import SHAPES, check_caption
from s02_data import VAL
from s03_first_stage import decode, encode
from s06_guidance import samples

rebuilt, drawn = decode(encode(VAL.images)), samples(3.0, 25)
for shape in SHAPES:
    rows = [i for i, o in enumerate(VAL.objects) if len(o) == 1 and o[0].shape == shape]
    a = sum(check_caption(rebuilt[i], VAL.captions[i])["shape"] for i in rows) / len(rows)
    b = sum(check_caption(drawn[i], VAL.captions[i])["shape"] for i in rows) / len(rows)
    print(f"{shape:8} ({len(rows):2} captions): rebuilt {a:.3f}, samples {b:.3f}")
