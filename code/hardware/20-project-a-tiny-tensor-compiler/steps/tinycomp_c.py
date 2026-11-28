"""C++ from the loop IR, compiled by g++ -O2 into a shared library and called through
ctypes: one function per group, each buffer a pointer to float64, shapes compiled in."""
import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from tinycomp_fuse import fuse
from tinycomp_loops import index, lower

HEADER = """#include <math.h>
static inline double gelu(double a) {
  return 0.5 * a * (1.0 + tanh(0.7978845608 * (a + 0.044715 * a * a * a)));
}
"""
HEADER_EXP = """#include <math.h>
static inline double gelu(double a) {   // 0.5 (1 + tanh z) = 1 / (1 + exp(-2z))
  return a / (1.0 + exp(-1.5957691216 * (a + 0.044715 * a * a * a)));
}
"""
OPS = {"add": "{} + {}", "mul": "{} * {}", "exp": "exp({})", "gelu": "gelu({})"}


class CompileError(RuntimeError):
    pass


def safe(name):
    return f"b_{name}"                             # no buffer can be called exp or gelu


def c_function(kernel, prefix="k_", cname=safe):
    name, reads, out, body = kernel
    params = [f"const double* {cname(r)}" for r in reads] + [f"double* {cname(out)}"]
    head = f'extern "C" void {prefix}{name}('
    sep = ", " if len(head) + len(", ".join(params)) < 82 else ",\n" + " " * len(head)
    lines = [f"{head}{sep.join(params)}) {{"]

    def emit(stmts, d):
        pad = "  " * d
        for s in stmts:
            if s[0] == "for":
                lines.append(f"{pad}for (long {s[1]} = 0; {s[1]} < {s[2]}; ++{s[1]}) {{")
                emit(s[3], d + 1)
                lines.append(pad + "}")
            elif s[0] == "load":
                lines.append(f"{pad}double {s[1]} = {cname(s[2])}[{s[3]}];")
            elif s[0] == "op":
                lines.append(f"{pad}double {s[1]} = {OPS[s[2]].format(*s[3])};")
            elif s[0] == "init":
                lines.append(f"{pad}double {s[1]} = 0.0;")
            elif s[0] == "acc":
                lines.append(f"{pad}{s[1]} += {s[2]};")
            else:
                lines.append(f"{pad}{cname(s[1])}[{s[2]}] = {s[3]};")
    emit(body, 1)
    return "\n".join([*lines, "}"])


def compile_c(source, flags=("-O2",)):
    """Compiles source into a shared library and loads it; g++'s errors raise CompileError."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "kernels.cpp").write_text(source, encoding="utf8")
        run = subprocess.run(["g++", *flags, "-shared", "-fPIC", "-o", "kernels.so",
                              "kernels.cpp"], cwd=tmp, capture_output=True, text=True,
                             env=dict(os.environ, LC_ALL="C"))     # plain quotes in errors
        if run.returncode:
            raise CompileError(run.stderr)
        return ctypes.CDLL(str(Path(tmp, "kernels.so")))


def counted(graph, kernels):
    """Bytes allocated (every kernel's output) and moved (inputs read once, output written)."""
    size = {n.name: 8 * int(np.prod(n.shape)) for n in graph.nodes}
    return (sum(size[k[2]] for k in kernels),
            sum(size[b] for k in kernels for b in (*k[1], k[2])))


class Compiled:
    """A graph's kernels, called in order on buffers allocated for each group's root."""

    def __init__(self, graph, lib, kernels, prefix="k_"):
        self.graph, self.kernels = graph, kernels
        self.functions = [getattr(lib, prefix + k[0]) for k in kernels]
        for f, k in zip(self.functions, kernels, strict=True):
            f.argtypes, f.restype = [ctypes.c_void_p] * (len(k[1]) + 1), None
        self.allocated, self.moved = counted(graph, kernels)

    def __call__(self, inputs):
        buffers = {n.name: np.ascontiguousarray(inputs[n.name], dtype=np.float64)
                   for n in self.graph.nodes if n.op == "input"}
        for f, (_, reads, out, _) in zip(self.functions, self.kernels, strict=True):
            buffers[out] = np.empty(next(n.shape for n in self.graph.nodes if n.name == out))
            f(*(buffers[r].ctypes.data for r in reads), buffers[out].ctypes.data)
        return buffers[self.graph.output.name]


def kernels_of(graph, indexer=index):
    return [lower(group, indexer) for group in fuse(graph)]


def source_of(kernels, prefix="k_", cname=safe, header=HEADER):
    return header + "\n".join(c_function(k, prefix, cname) for k in kernels) + "\n"


def compile_graph(graph, indexer=index, cname=safe, header=HEADER, flags=("-O2",)):
    kernels = kernels_of(graph, indexer)
    library = compile_c(source_of(kernels, cname=cname, header=header), flags)
    return Compiled(graph, library, kernels)
