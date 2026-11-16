from s01_ema import shrink
from s05_duplicates import BASE, COUNTS, PLANTED, with_copies


def average_hash(images, size=16):
    """size^2 bits per image: which pixels of its small version are above its own mean."""
    small = shrink(images, size).flatten(1)
    return [tuple(row) for row in (small > small.mean(1, keepdim=True)).tolist()]


def deduplicate(images):
    """The first image of each hash, in order."""
    seen, keep = set(), []
    for i, h in enumerate(average_hash(images)):
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return images[keep]


if __name__ == "__main__":
    data = with_copies()
    clean = deduplicate(data)
    copies = len(data) - len(BASE) - len(COUNTS)
    print(f"{len(data):,} images, {len(clean):,} after deduplication:"
          f" {len(data) - len(clean):,} removed, against {copies:,} planted copies")
    kept = set(average_hash(clean))
    lost = sum(h not in kept for h in average_hash(PLANTED))
    print(f"planted images with no copy left: {lost}; distinct images merged with another:"
          f" {len(BASE) + len(PLANTED) - len(clean)}")
