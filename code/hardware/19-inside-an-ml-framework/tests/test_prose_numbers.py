"""The numbers chapter 19's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s03 and s04 are measured and
checked by their order and by what the prose says of them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/19-inside-an-ml-framework.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_calls_and_keys():
    s01 = out("s01")
    assert "x + y: 1 calls aten.add.Tensor" in s01 and "backward(): 6 calls" in s01
    assert "aten.ones.default, aten.t.default, aten.addmm.default" in s01
    s02 = out("s02")
    assert "tensor keys: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)" in s02
    assert "plain + weight, no_grad: first AutogradCPU" in s02
    assert "inference tensors, inference_mode: first BackendSelect" in s02
    assert "plain + plain, autocast: first AutocastCPU" in s02


def test_flops():
    s05 = out("s05")
    assert "362 operator calls, 30 operators" in s05 and "362 operator calls, of 30 operators" in TEX
    assert s05.count("456,130,560") == 3 and "456,130,560" in TEX


def test_custom_operator():
    s06 = out("s06")
    assert "hw::bias_gelu(Tensor x, Tensor bias) -> Tensor" in s06
    assert "1.2e-07" in s06 and "1.2 \\times 10^{-7}" in TEX
    assert "Meta, Autograd[alias], CompositeExplicitAutograd[alias]" in s06
    assert "There was no fake impl registered" in out("s07")
    assert "shape (1024, 4096)" in out("s08") and "compiled equals eager: True" in out("s08")
    assert "after: gradcheck True" in out("s09")
    assert "Argument x is not defined as mutable but was mutated" in out("s10")
    s11 = out("s11")
    assert "path: mul:Logging -> mul:Autograd -> mul:CPU -> add:Logging" in s11
    assert "dz/dw = [2. 2. 2.]; lab.micro alone: [2. 2. 2.]" in s11


def test_measured_order():
    s03 = out("s03")
    fits = {m: float(a) for m, a in re.findall(r"(autograd on|no_grad|inference_mode) +a = +([\d.]+)", s03)}
    assert fits["autograd on"] > fits["no_grad"] > fits["inference_mode"]
    s04 = out("s04")
    assert re.search(r"the benchmark is ([\d.]+) times too slow", s04)
    assert float(re.search(r"the benchmark is ([\d.]+) times", s04).group(1)) > 1.2
    assert "ATen operators, counting each overload: 3,113" in out("s01") and "3,113" in TEX
