from dictionary import SITE, activations, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import sae_report

model, _ = base_model("base")
sae = dictionary(m=1024, k=16)
xv, _ = activations("val", windows=256, seed=3)
r = sae_report(sae, xv, model.eval(), SITE, load_corpus("base").val)
print(f"L0 {r['l0']:.1f}   fraction of variance unexplained {r['fvu']:.3f}   "
      f"dead {r['dead']:.3f}")
print(f"held-out loss: clean {r['loss_clean']:.3f}, SAE spliced in {r['loss_spliced']:.3f}, "
      f"site mean-ablated {r['loss_ablated']:.3f}")
print(f"loss recovered: {r['loss_recovered']:.3f}")
