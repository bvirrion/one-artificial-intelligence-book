"""Image tokens (Book 10, ch. 21): how many tokens an image costs at a patch size, for our
scenes and for larger images, and the size of the attention matrix each implies."""

ROWS = (("our scenes", 32, 4), ("224 px, patch 16", 224, 16), ("336 px, patch 14", 336, 14),
        ("1024 px, patch 16", 1024, 16))

if __name__ == "__main__":
    print("image                 tokens   attention entries per head and layer")
    for label, size, patch in ROWS:
        n = (size // patch) ** 2 + 1
        print(f"{label:<20} {n:7,d}   {n * n:12,d}")
