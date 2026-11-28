"""Out of memory with 40 MiB free: 16 tensors of 5 MiB fill four 20 MiB segments, every
other one is freed, and a 12 MiB request finds no free block large enough."""
from alloc import MIB, Allocator

alloc = Allocator(capacity=80 * MIB)
for i in range(16):
    alloc.malloc(f"t{i}", 5 * MIB)
for i in range(0, 16, 2):
    alloc.free(f"t{i}")
print(f"in use {alloc.allocated() / MIB:.0f} MiB, reserved {alloc.reserved() / MIB:.0f} MiB, "
      f"{len(alloc.segments)} segments")
alloc.malloc("big", 12 * MIB)
