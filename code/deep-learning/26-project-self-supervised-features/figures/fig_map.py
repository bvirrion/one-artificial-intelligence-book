"""A 2-D map of 1,000 test images' features, untrained and VICReg, by t-SNE, as a CSV."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_design import test_y  # noqa: E402
from s02_baselines import untrained  # noqa: E402
from s05_noncontrastive import vicreg  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    columns = []
    for features in (untrained, vicreg):
        z = features(3_000, 0)[1][:1_000].numpy()
        xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(z)
        columns += [xy[:, 0], xy[:, 1]]
    rows = [",".join(f"{c[i]:.3f}" for c in columns) + f",{int(test_y[i])}" for i in range(1_000)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "map.csv").write_text("ux,uy,vx,vy,label\n" + "\n".join(rows) + "\n", encoding="utf8")
