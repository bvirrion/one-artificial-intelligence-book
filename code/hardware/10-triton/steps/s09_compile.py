"""s01's add and s04's softmax compiled by Triton for compute capability 8.0, with no GPU: the
stages of the pipeline, and what the compiled kernel claims from the device."""
from compiled import compile_for_a100, resources  # first: before triton is imported
from s01_add import add_kernel
from s04_softmax import softmax_kernel

add = compile_for_a100(add_kernel, {"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32",
                                    "n": "i32", "BLOCK": "constexpr"}, {"BLOCK": 1024})
print("stages:", " -> ".join(k for k in ("source", "ttir", "ttgir", "llir", "ptx", "cubin")
                             if k in add.asm))
soft = compile_for_a100(softmax_kernel, {"out_ptr": "*fp32", "in_ptr": "*fp32",
                                         "stride": "i32", "n_cols": "i32",
                                         "BLOCK": "constexpr"}, {"BLOCK": 1024})
for name, k in (("add, BLOCK 1024", add), ("softmax, BLOCK 1024", soft)):
    r = resources(k)
    print(f"{name:20s}: {k.metadata.num_warps} warps, {r['REG']} registers a thread,"
          f" {k.metadata.shared} bytes shared, {r['LOCAL']} bytes local")
ptx = add.asm["ptx"]
print("add's PTX:", len(ptx.splitlines()), "lines;",
      sum(" ld.global" in x for x in ptx.splitlines()), "global loads,",
      sum(" st.global" in x for x in ptx.splitlines()), "global stores")
