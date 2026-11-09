import hashlib
import random
from collections import OrderedDict

ENCODE_MS, TOKENS, WIDTH = 100, 784, 4096  # a 448 px image (step 3); a 6.7B model's width


class EncoderCache:  # the encoder's output by a hash of the image's bytes; LRU
    def __init__(self, capacity):
        self.capacity, self.held, self.hits, self.misses = capacity, OrderedDict(), 0, 0

    def get(self, image: bytes, encode):
        key = hashlib.sha256(image).hexdigest()
        if key in self.held:
            self.hits += 1
            self.held.move_to_end(key)
        else:
            self.misses += 1
            self.held[key] = encode(image)
            if len(self.held) > self.capacity:
                self.held.popitem(last=False)
        return self.held[key]


def trace(n=20_000, images=2_000, skew=1.1, seed=21):  # popular images return: Zipf
    rng = random.Random(seed)
    weights = [1 / (k + 1) ** skew for k in range(images)]
    return [f"image {k}".encode() for k in rng.choices(range(images), weights, k=n)]


if __name__ == "__main__":
    requests = trace()
    mib = TOKENS * WIDTH * 2 / 2**20  # one entry: 784 vectors of 4,096 numbers in 16 bits
    print(f"{len(requests):,} image requests, {len(set(requests)):,} distinct images")
    print("entries   memory (GiB)   hits   encoder time saved")
    for capacity in (10, 100, 500, 2_000):
        cache = EncoderCache(capacity)
        for image in requests:
            cache.get(image, encode=lambda image: None)  # the output's value does not matter
        print(f"{capacity:7,} {capacity * mib / 1024:12.1f} {cache.hits / len(requests):8.1%}"
              f" {cache.hits * ENCODE_MS / 60_000:12.1f} min")
