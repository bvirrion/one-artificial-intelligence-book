import math

KV = {"BASE": 4096, "6.7B, 16-bit": 524_288}  # bytes of keys and values a token (chapter 12)


def image_tokens(width, height, patch):  # one token for each patch of patch x patch pixels
    return math.ceil(width / patch) * math.ceil(height / patch)


if __name__ == "__main__":
    print("image (px)    patch 14  patch 16  patch 28  patch 32  KV at 16, BASE  at 16, 6.7B")
    for side in (224, 448, 672, 896, 1344):
        n = [image_tokens(side, side, p) for p in (14, 16, 28, 32)]
        kv = [n[1] * b for b in KV.values()]
        print(f"{side:4} x {side:<4} {n[0]:9,} {n[1]:9,} {n[2]:9,} {n[3]:9,}"
              f" {kv[0] / 2**20:10.1f} MiB"
              f" {kv[1] / 2**30:9.2f} GiB")
    print(f"a 1920 x 1080 screenshot at patch 28: {image_tokens(1920, 1080, 28):,} tokens")
