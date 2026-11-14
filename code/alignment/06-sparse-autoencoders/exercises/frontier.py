"""Weekend problem: twelve dictionaries on BASE's residual stream after block 1, three sizes
and four sparsities, graded on held-out text; and four L1 dictionaries for comparison."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dictionary import SITE, activations, dictionary  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.sae import sae_report  # noqa: E402

model, _ = base_model("base")
model.eval()
val = load_corpus("base").val
xv, _ = activations("val", windows=256, seed=3)
print("    m    k     L0    FVU    dead   loss spliced   loss recovered")
runs = [(m, k, None) for m in (256, 1024, 4096) for k in (4, 8, 16, 32)]
for m, k, l1 in runs + [(1024, None, l1) for l1 in (0.01, 0.03, 0.1, 0.3)]:
    r = sae_report(dictionary(m=m, k=k, l1=l1), xv, model, SITE, val)
    name = f"{k:4d}" if k else f"L1 {l1}"
    print(f"{m:5d} {name:>4}  {r['l0']:5.1f}  {r['fvu']:.3f}  {r['dead']:.3f}  "
          f"{r['loss_spliced']:13.3f}  {r['loss_recovered']:15.3f}")
print(f"clean {r['loss_clean']:.3f}, mean-ablated {r['loss_ablated']:.3f}")
