"""Two kernels on a 64 x 64 tile: a copy, and a transpose. The
transpose needs the tile in another layout; TTGIR shows a ttg.convert_layout, and the
compiled kernel pays for it in shared memory, stores, loads and a barrier, visible in
nothing above TTGIR."""
from lowering import compile_for_a100, no_loc  # first: compile, never interpret

# isort: split
import triton
import triton.language as tl


@triton.jit
def copy_kernel(x_ptr, out_ptr, B: tl.constexpr):
    r = tl.arange(0, B)
    tile = tl.load(x_ptr + r[:, None] * B + r[None, :])
    tl.store(out_ptr + r[:, None] * B + r[None, :], tile)


@triton.jit
def transpose_kernel(x_ptr, out_ptr, B: tl.constexpr):
    r = tl.arange(0, B)
    tile = tl.load(x_ptr + r[:, None] * B + r[None, :])
    tl.store(out_ptr + r[:, None] * B + r[None, :], tl.trans(tile))


SIGNATURE = {"x_ptr": "*fp32", "out_ptr": "*fp32", "B": "constexpr"}
if __name__ == "__main__":
    for fn in (copy_kernel, transpose_kernel):
        k = compile_for_a100(fn, SIGNATURE, {"B": 64}, num_warps=4)
        ttgir, ptx = no_loc(k.asm["ttgir"]), k.asm["ptx"]
        print(f"{fn.__name__}: {ttgir.count('ttg.convert_layout')} convert_layout,"
              f" {k.metadata.shared} B shared")
        print(f"    PTX: {ptx.count('st.shared')} st.shared, {ptx.count('ld.shared')}"
              f" ld.shared, {ptx.count('bar.sync')} bar.sync")
        for line in ttgir.splitlines():
            if line.startswith("#blocked"):
                name, fields = line.split(" = #ttg.blocked<{")
                print(f"    {name}: {fields.split(', order')[0].replace(' = ', ' ')}")
