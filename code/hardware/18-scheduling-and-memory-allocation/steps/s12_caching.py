"""A training loop whose batches change length: each step allocates the activations of 4
blocks for T tokens and frees them. Requests against the device's reservations."""
import random

from alloc import MIB, Allocator

rng, alloc = random.Random(0), Allocator(capacity=1 << 40)
requests = high = 0
for step in range(1, 201):
    T = rng.randint(64, 2048)
    for layer in range(4):                     # d = 512 and a 4x hidden layer, at 4 bytes
        for name, nbytes in (("x", T * 512 * 4), ("h", T * 2048 * 4), ("g", T * 2048 * 4)):
            alloc.malloc(f"{name}{layer}", nbytes)
            requests += 1
    high = max(high, alloc.allocated())
    for tag in list(alloc.live):
        alloc.free(tag)
    if step in (1, 10, 50, 200):
        print(f"step {step:3d}: T {T:4d}; {requests:4d} requests, {alloc.device_calls:3d} "
              f"reservations; most in use {high / MIB:6.2f} MiB, "
              f"reserved {alloc.reserved() / MIB:6.2f} MiB")
