"""Each number chapter 8's prose quotes from a run: the phrase is in the text and the captured
output prints it."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/08-profilers.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split()[3:])


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_tracing():
    both("step 19.12 ms", "the step takes 19.12 ms", "s01_program")
    both("product 87%, bookkeeping 13%",
         "the product 87\\,\\% of it and the bookkeeping 13\\,\\%", "s01_program")
    both("product 20 339.8 64%", "falls from 87\\,\\% to 64\\,\\%", "s02_cprofile")
    both("helper 1000000", "1,000,000 calls of the helper", "s02_cprofile")
    shares = [int(m) for m in re.findall(r"(\d+)%", out("s02_cprofile"))[1:]]
    assert sum(shares) == 35 and "add up to 35\\,\\%" in TEX
    both("x3.73", "3.73 times slower", "s03_overhead")
    both("69 ns for each of 100,001", "69 ns per call", "s03_overhead")


def test_sampling():
    both("thread switch interval 5 ms", "every 5 ms, its switch interval", "s04_sampler")
    both("product 774 samples 99.7%", "99.7\\,\\% of the samples", "s04_sampler")
    both("product 783 samples 88.2%", "88.2\\,\\% and 87.7\\,\\%", "s05_switch")
    both("product 753 samples 87.7%", "88.2\\,\\% and 87.7\\,\\%", "s05_switch")
    both("product inclusive 88.5%", "the product is 88.5\\,\\%", "s06_stacks")
    both("helper inclusive 4.4%", "the helper alone 4.4\\,\\%", "s06_stacks")
    both("depth 0 step from 0 width 866", "of 866 samples", "s07_flame")
    both("product from 100 width 766", "the product's box is 766 wide", "s07_flame")


def test_inside_and_timelines():
    both("all in ['layer']", "every sample in the one Python function", "s08_inside_c")
    both("aten::mm 63.6%", "product at 63.6\\,\\%", "s08_inside_c")
    both("aten::_softmax 31.8%", "softmax at 31.8\\,\\%", "s08_inside_c")
    both("506 top-level", "506 top-level operators", "s09_timeline")
    both("span 15.52 ms: in operators 87%, between them 13%", "87\\,\\% of a 15.52 ms step",
         "s09_timeline")
    both("505 gaps", "five largest of 505 gaps hold 37\\,\\%", "s09_timeline")
    both("(+0.05 untraced)", "0.05 to 0.08 ms", "s10_own_tracer")
    both("(+0.08 untraced)", "0.05 to 0.08 ms", "s10_own_tracer")


def test_device_and_aliasing():
    both("loss.item() 1805 us (90%)", "charges 90\\,\\% of the step to loss.item()",
         "s11_async_model")
    both("step 2200 us (+10%)", "costs 10\\,\\% more time", "s11_async_model")
    both("device busy 40%", "idle 60\\,\\% of the time", "s11_async_model")
    both("flush 98.4%", "finds the flush in 98.4\\,\\%", "s12_aliasing")
    both("flush 30.6%", "at a random phase, 30.6\\,\\%", "s12_aliasing")
    both("flush 29.7%", "the stopwatch says 29.7\\,\\%", "s12_aliasing")
    assert round(1.96 * (0.88 * 0.12 / 900) ** 0.5 * 100, 1) == 2.1 and "\\approx 2.1$" in TEX
