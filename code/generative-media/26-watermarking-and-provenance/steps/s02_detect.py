"""The detector on the first n tokens of each text, plain and marked: the mean z-score, the
lowest marked one, and the share of texts above the threshold."""
from mark import THRESHOLD, green_table, texts, z_score

if __name__ == "__main__":
    table = green_table()
    plain, marked = texts("plain")[0], texts("marked")[0]
    print(f"threshold z > {THRESHOLD}")
    for n in (25, 50, 100, 200, 400):
        zp, zm = z_score(plain[:, :n], table), z_score(marked[:, :n], table)
        print(f"{n:3d} tokens  plain: mean z {zp.mean():5.2f},"
              f" flagged {int((zp > THRESHOLD).sum()):3d}"
              f"   marked: mean z {zm.mean():5.2f}, lowest {zm.min():5.2f},"
              f" flagged {int((zm > THRESHOLD).sum()):3d} of 100")
