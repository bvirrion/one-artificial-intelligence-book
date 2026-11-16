"""Preference pairs read off the scene record: a question about one object, the answer the
record gives as chosen, the other as rejected. All about absent objects, or half and half."""
from post import preference_pairs

if __name__ == "__main__":
    for share in (0.0, 0.5):
        _, pairs = preference_pairs(share)
        yes = sum(c == "yes" for _, _, c, _ in pairs)
        print(f"share {share}: {len(pairs):,d} pairs, chosen 'yes' in {yes:,d}")
        for i, q, c, r in pairs[:2]:
            print(f"   scene {i}: {q}  chosen {c!r}, rejected {r!r}")
