import vault
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus

KEY = b"held by the key service"
ROLES = {"serving": KEY, "training": KEY, "analytics": None}  # who is given the key
model, _ = base_model("base")
sealed = vault.seal(model.state_dict(), KEY, nonce=b"release-1")
val = load_corpus().val[:20_000]
print(f"sealed: {len(sealed[1]):,} bytes; validation loss {full_loss(model, val):.3f}")
for role, key in ROLES.items():
    try:
        weights = vault.unseal(sealed, key or b"")
    except PermissionError as refused:
        print(f"{role:<10} {refused}")
        continue
    copy, _ = base_model("base")
    copy.load_state_dict(weights)
    print(f"{role:<10} opened the weights; validation loss {full_loss(copy, val):.3f}")
