from dictionary import SITE, activations, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import sae_report

model, _ = base_model("base")
val = load_corpus("base").val
xv, _ = activations("val", windows=256, seed=3)
for tied in (False, True):
    sae = dictionary(m=1024, k=16, tied=tied)  # encoder started as the decoder's transpose?
    r = sae_report(sae, xv, model.eval(), SITE, val)
    print(f"encoder tied at the start: {tied!s:5}  dead {r['dead']:.3f} "
          f"({round(r['dead'] * sae.m)} of {sae.m})  FVU {r['fvu']:.3f}  "
          f"loss recovered {r['loss_recovered']:.3f}")
