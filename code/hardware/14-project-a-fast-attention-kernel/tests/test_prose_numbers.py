"""The numbers chapter 14's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/14-project-a-fast-attention-kernel.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def both(in_output, in_tex, stem):
    assert in_output in out(stem), (stem, in_output)
    assert in_tex in TEX, in_tex


def test_correctness():
    both("lab.gpt's lines: 140 of 140 shapes pass, largest difference 8.7e-07", "$8.7$ and", "s01")
    both("largest difference 9.2e-07", "$9.2 \\times 10^{-7}$", "s01")
    both("kernel, no mask: 140 of 140 shapes pass, largest difference 6.6e-07",
         "$6.6 \\times 10^{-7}$", "s02")
    assert out("s03").count("140 of 140") == 5 and "tiles 128 x 64: 140 of 140" in out("s03")
    both("all shapes: 8 of 140 shapes pass, largest difference 8.6e-07", "the same 132 shapes",
         "s04")
    both("outputs wrong: 0; padding written: 132", "$8.6 \\times 10^{-7}$", "s04")


def test_mutants():
    s05 = out("s05")
    assert s05.count("caught") == 5 and "SURVIVES" not in s05
    for phrase, tex in (("no rescale caught: 99/140", "41 shapes pass it"),
                        ("scale 1/d caught: 137/140", "by up to 2.2"),
                        ("float16 accumulator caught: 140/140", "$1.1 \\times 10^{-3}$"),
                        ("row mask <= T caught: 132/140 shapes fail, 0 wrong, 132 past the end",
                         "caught only by the check of the padding")):
        both(phrase, tex, "s05")


def test_traffic():
    s06 = out("s06")
    assert s06.count("equal True") == 6
    both("98,304 distinct, each read 3.33 times", "98,304 bytes", "s06")
    both("T 128: lab.gpt 2.3 MiB, kernel 0.44 MiB, ratio 5.2", "from 5.2 at $T = 128$", "s07")
    both("T 2048: lab.gpt 520.0 MiB, kernel 67.00 MiB, ratio 7.8", "520.0~MiB", "s07")
    both("bmm.default, div.Tensor, masked_fill.Scalar, _softmax.default, bmm.default",
         "five operations", "s07")


def test_compiled():
    both("d 32, 32 x 32, 4 warps 2 stages: 156 registers", "156 a thread", "s08")
    both("d 32, 128 x 128, 4 warps 2 stages: 255 registers, 744 B stack", "744 bytes", "s08")
    both("d 32, 256 x 128, 4 warps 2 stages: 32 registers, 7672 B stack", "7,672 bytes", "s08")
    both("320.0 KiB shared, TOO BIG", "320~KiB", "s08")


def test_model():
    both("dQ, dK, dV differ from autograd by at most 1.3e-06, 2.4e-06", "$2.4 \\times 10^{-6}$",
         "s09")
    both("kernel : loss 2.436545, difference 2.4e-07; largest gradient difference 1.5e-07",
         "$1.5 \\times 10^{-7}$", "s10")
    both("1/d : loss 3.819848, +1.383 nats a token", "1.383 nats", "s10")
    assert out("s11").endswith("accepted") and out("s11").count("PASS") == 6
