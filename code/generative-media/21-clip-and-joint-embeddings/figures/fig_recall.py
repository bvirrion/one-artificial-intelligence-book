"""Chart data: image-to-text recall at 1 on held-out combinations for each cached run: the
three temperatures at batch 128, and the three batch sizes with a learned temperature."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from common import UNSEEN, recall  # noqa: E402
from lab import clip_small  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "recall.csv", "w", encoding="utf8") as f:
    f.write("run,group,i2t1,t2i1\n")
    for name, group in (("fixed_1", "temperature"), ("fixed_14", "temperature"),
                        ("learned", "both"), ("batch_16", "batch"), ("batch_512", "batch")):
        r = recall(clip_small.clip_model(name)[0], UNSEEN)
        f.write(f"{name},{group},{r['i2t@1']:.1f},{r['t2i@1']:.1f}\n")
