"""Exercise 6: the exposure of one copy of the secret after 1, 2, 4, 8 and 16 epochs."""
from lab.privacy_attacks import exposure, finetune_records

for epochs in (1, 2, 4, 8, 16):
    model, tok = finetune_records(epochs=epochs, secrets=[(7, "3141", 1)])
    bits = exposure(model, tok, 7, "3141")
    print(f"{epochs:>2} epochs: exposure {bits:5.2f} bits, rank {10_000 / 2 ** bits:6.0f}")
