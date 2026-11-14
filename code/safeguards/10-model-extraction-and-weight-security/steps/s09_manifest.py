import vault
from lab.base_model import base_model

key = b"held by the release service only"  # a stand-in for a key in a key service
model, _ = base_model("base")
state = {name: t.detach().clone() for name, t in model.state_dict().items()}
entries = vault.manifest(state)
signature = vault.sign(entries, key)
print(f"{len(entries)} tensors in the manifest, signature {signature[:16]}...")
vault.load_checked(state, entries, signature, key)
print("the trained weights: accepted")
state["head.weight"][0, 0] += 1e-3  # one weight changed after release
for name, forged in (("one weight changed", entries),
                     ("weight and manifest changed", {**entries, **vault.manifest(state)})):
    try:
        vault.load_checked(state, forged, signature, key)
    except PermissionError as refused:
        print(f"{name}: refused, {refused}")
