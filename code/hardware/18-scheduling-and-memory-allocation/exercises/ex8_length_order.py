"""s12's 200 steps with the same lengths in random, increasing and decreasing order, with
PyTorch's segment rules and then with segments of their own size under 10 MiB too:
device reservations and the bytes reserved at the end."""
import random

import common  # noqa: F401

# isort: split
import alloc
from alloc import MIB, Allocator

rng = random.Random(0)
lengths = [rng.randint(64, 2048) for _ in range(200)]
rules = {"20 MiB segments under 10 MiB": alloc.segment_size,
         "own-size segments": lambda size: 2 * MIB if size <= MIB else -(-size // (2 * MIB)) * 2 * MIB}
for rule, segment_size in rules.items():
    alloc.segment_size = segment_size
    print(rule)
    for label, order in (("random", lengths), ("increasing", sorted(lengths)),
                         ("decreasing", sorted(lengths, reverse=True))):
        allocator, high = Allocator(capacity=1 << 40), 0
        for T in order:
            for layer in range(4):
                for name, nbytes in (("x", T * 512 * 4), ("h", T * 2048 * 4), ("g", T * 2048 * 4)):
                    allocator.malloc(f"{name}{layer}", nbytes)
            high = max(high, allocator.allocated())
            for tag in list(allocator.live):
                allocator.free(tag)
        print(f"  {label:10s}: {allocator.device_calls:3d} reservations, reserved "
              f"{allocator.reserved() / MIB:6.2f} MiB for at most {high / MIB:5.2f} MiB in use")
