"""Each number chapter 7's prose quotes from a run: the phrase is in the text and the captured
output prints it, with the decisions the text relies on."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/07-project-speed-up-a-training-step.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split()[3:])


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_baseline_noise_and_profile():
    both("1.072, 0.950, 0.927, 0.952, 1.050", "1.072, 0.950, 0.927, 0.952 and 1.050",
         "s05_fused_adamw")
    both("median 14.8 ms, blocks from 13.9 to 15.6 ms", "from 13.9 to 15.6 ms", "s01_baseline")
    both("0.999, 95% interval [0.959, 1.029]", "reaches 0.041 below 1", "s02_noise")
    both("noise floor from s02: 0.041", "$1 - f = 0.959$", "s04_acceptance")
    both("0.978 [0.950, 1.022]", "Its median, 0.978", "s04_acceptance")
    both("matrix products 49.9%", "49.9\\,\\%", "s03_profile")
    both("dispatch 9.6%", "9.6\\,\\% of views", "s03_profile")
    both("clip and AdamW 7.6%", "the update is 7.6\\,\\%", "s03_profile")


def test_changes():
    both("foreach: time / baseline 0.997 [0.958, 1.014]",
         "foreach at 0.997, inside $[0.958, 1.014]$", "s05_fused_adamw")
    both("fused: time / baseline 0.950 [0.923, 1.006]", "its interval reaches 1.006",
         "s05_fused_adamw")
    both("0.937 [0.908, 0.950]: lower", "a 6.3\\,\\% gain", "s06_attention")
    both("9.5e-07: within margin", "$9.5 \\times 10^{-7}$", "s06_attention")
    both("0.923 [0.908, 0.938]: lower", "faster, 0.923", "s07_wrong_mask")
    both("1.0e-01: DIFFERENT", "with a difference of 0.10", "s07_wrong_mask")
    both("baseline 4.204, no mask 4.131", "4.131 against 4.204", "s07_wrong_mask")
    both("compiled 13.6 s", "pays 13.6 s of compiling", "s08_compile")
    both("0.952 [0.922, 0.987]: no difference shown", "its interval reaches 0.987",
         "s08_compile")
    both("the time of 909 eager steps", "909 eager steps", "s08_compile")
    both("7.946 [7.775, 8.089]: higher", "7.946 times as long", "s09_bf16")
    both("6.0e-03: within margin", "the 0.006 difference", "s09_bf16")
    both("median 33 us", "33 microseconds", "s10_batch_build")
    both("1.016 [0.955, 1.069]", "from 0.955 to 1.069", "s10_batch_build")


def test_together_and_report():
    both("measured 0.880 [0.868, 0.906], product of singles 0.890", "from 0.868 to 0.906",
         "s11_together")
    both("product of singles 0.847", "0.890 and 0.847", "s11_together")
    both("first step 9.93 s", "9.93 s", "s11_together")
    both("SDPA attention 0.937 [0.908, 0.950] within margin KEEP",
         "SDPA attention and the SDPA", "s12_report")
    both("11,624 at best, 18,889 at the median, 69,744 at worst",
         "about 11,600 at the best end", "s12_report")
    both("pays back after 44,076 steps", "pays back after 44,076 steps", "s12_report")
    for name in ("AdamW foreach", "SDPA, no causal mask", "bfloat16 autocast", "torch.compile"):
        found = re.search(re.escape(name) + r" [\d.]+ \[[\d., ]+\] [a-zA-Z -]+ REJECT",
                          out("s12_report"))
        assert found, name
    assert "SDPA + fused AdamW 0.880 [0.868, 0.906] within margin KEEP" in out("s12_report")


def test_arithmetic_in_the_text():
    assert round(15.6 / 13.9 - 1, 2) == 0.12 and "disagree by 12\\,\\%" in TEX
    assert round(13.6 / (0.048 * 0.015), -3) == 19000 and "about 19,000 steps" in TEX
    assert round(1e-3 / 9.5e-7, -3) == 1000 and "a thousand times wider" in TEX
    assert 2 ** -21 * 2 == 9.5367431640625e-07  # two units in the last place of a loss near 4
