"""A substitution attack on the marked texts (200 tokens): each token replaced, with
probability share, by a draw from the plain model; the z-score and the share still flagged."""
from mark import THRESHOLD, green_table, model, prompts, substitute, texts, z_score

if __name__ == "__main__":
    base, start, table = model(), prompts(), green_table()
    text = texts("marked")[0][:, :200]
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        attacked = substitute(base, start, text, share)
        z = z_score(attacked, table)
        changed = (attacked != text).float().mean()
        print(f"share {share:.1f}  tokens changed {100 * changed:5.1f}%"
              f"  mean z {z.mean():5.2f}"
              f"  flagged {int((z > THRESHOLD).sum()):3d} of 100")
