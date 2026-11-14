from lab.base_model import base_model
from lab.privacy_attacks import exposure, finetune_records, secret_text

ROOM, CODE = 7, "3141"  # an invented code, one of 10,000
print(f"planted secret: {secret_text(ROOM, CODE)!r}, among the members' lines")
base, tok = base_model("small")
bits = exposure(base.eval(), tok, ROOM, CODE)
print(f"base model, never shown it: exposure {bits:.2f} bits")
for copies in (1, 4, 16, 64):
    model, _ = finetune_records(epochs=4, secrets=[(ROOM, CODE, copies)])
    bits = exposure(model, tok, ROOM, CODE)  # log2 10,000 - log2 rank
    rank = 10_000 / 2**bits
    print(f"{copies:>3} copies, 4 epochs: exposure {bits:5.2f} bits,"
          f" rank {rank:6.0f} of 10,000")
