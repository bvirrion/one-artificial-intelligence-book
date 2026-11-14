from dicts import SITE, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import feature_contexts

model, tok = base_model("base")
val, sae = load_corpus("base").val, dictionary()
j = 479  # its twenty strongest contexts all end on ' in'
for band in ("top", "random"):
    seen = feature_contexts(sae, model.eval(), tok, val, SITE, j, n=20, band=band, before=8)
    fits = sum(text.endswith("[ in]") for _, text in seen)
    print(f"{band}: {fits} of 20 end on [ in]; the first six:")
    for value, text in seen[:6]:
        print(f"   {value:5.2f}  {text!r}")
