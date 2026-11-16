"""Where the mark cannot be placed: the same marked sampler at temperature 0.5, where the model
is surer of each token, and its texts in thirds by the model's mean entropy. 200 tokens each."""
import torch
from mark import THRESHOLD, green_table, texts, z_score

if __name__ == "__main__":
    table = green_table()
    for name, label in (("marked", "temperature 1.0"), ("cold", "temperature 0.5")):
        text, entropy = texts(name)
        text, entropy = text[:, :200], entropy[:, :200].mean(1)
        z = z_score(text, table)
        print(f"{label}  entropy {entropy.mean():.2f} nats   mean z {z.mean():5.2f},"
              f" flagged {int((z > THRESHOLD).sum())} of 100")
    order = torch.argsort(entropy)
    thirds = (order[:33], order[33:67], order[67:])
    for name, rows in zip(("lowest", "middle", "highest"), thirds, strict=True):
        print(f"  {name:<7} third  entropy {entropy[rows].mean():.2f} nats"
              f"   mean z {z[rows].mean():5.2f}, flagged {int((z[rows] > THRESHOLD).sum())}"
              f" of {len(rows)}")
