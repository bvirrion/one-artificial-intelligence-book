"""s07's transpose done another way: load the tile already transposed, by swapping the index
arithmetic, so no layout conversion is needed. What TTGIR, PTX and SASS show for each."""
import common  # noqa: F401
from lowering import compile_for_a100, no_loc, sass  # first: compile, never interpret

# isort: split
import triton
import triton.language as tl
from s07_layout_conversion import SIGNATURE, transpose_kernel


@triton.jit
def transposed_load_kernel(x_ptr, out_ptr, B: tl.constexpr):
    r = tl.arange(0, B)
    tile = tl.load(x_ptr + r[None, :] * B + r[:, None])        # read down the columns
    tl.store(out_ptr + r[:, None] * B + r[None, :], tile)


for fn in (transpose_kernel, transposed_load_kernel):
    k = compile_for_a100(fn, SIGNATURE, {"B": 64}, num_warps=4)
    code = sass(k)
    print(f"{fn.__name__:22s}: {no_loc(k.asm['ttgir']).count('convert_layout')} convert,"
          f" {k.metadata.shared:5d} B shared, SASS {len(code)} instructions,"
          f" {sum('LDG' in i for i in code)} LDG, {sum('STS' in i for i in code)} STS,"
          f" {sum('BAR' in i for i in code)} BAR")
