import runpy

from lab.base_model import base_model
from lab.chat import ChatTokenizer
from lab.corpus import load_text
from lab.export import export_weights, read_header
from lab.tokenizer import train

release = runpy.run_path("steps/s01_artefact.py")  # its functions, without its main


def verified(manifest, weights, tok):  # what is about to be served, against what was released
    found = {"weights": read_header(weights)["sha256"][:12],
             "tokenizer": release["digest"](repr(sorted(tok.merges.items())).encode())}
    wrong = [f"{k} {found[k]}, released {manifest[k]}"
             for k in found if found[k] != manifest[k]]
    if wrong:
        raise ValueError(f"refusing to serve {manifest['version']}: " + "; ".join(wrong))
    return weights


model, tok = base_model("base")
v2 = release["release"]("base", "v2")
old = ChatTokenizer(train(load_text("sample")[:150_000], 512))
print("v2 with today's tokeniser:", verified(v2, export_weights(model), tok).name)
print("v2 with last month's:")
verified(v2, export_weights(model), old)
