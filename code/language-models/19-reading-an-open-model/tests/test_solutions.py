"""The solutions' numbers, recomputed from the transcribed configs and the formula: no file is downloaded."""
import dataclasses
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
from answers import (  # noqa: E402
    GPT1_HUB,
    PARAMS_JSON,
    SIZES,
    gpt1_count,
    gpt2_size,
    kv_cache_bytes,
    params_json_reader,
    vocab_interval,
)
from release import GPT2, OLMOE, TINYLLAMA, active, count, read  # noqa: E402

SOL = " ".join((ROOT / "parts/language-models/solutions/19-reading-an-open-model.tex").read_text("utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def test_bytes():
    assert count(read(GPT2))["total"] * 4 == 497_759_232 and 137_022_720 * 4 == 548_090_880
    assert count(read(TINYLLAMA))["total"] * 4 == 4_400_193_536
    assert count(read(OLMOE))["total"] * 2 == 13_838_323_712
    assert round(13_838_323_712 / 4_400_193_536, 1) == 3.1


def test_first_gpt():
    assert 40478 * 768 == 31_087_104 and 512 * 768 == 393_216
    assert 4 * 768**2 + 4 * 768 == 2_362_368 and 2 * 768 * 3072 + 3072 + 768 == 4_722_432
    assert 12 * (2_362_368 + 4_722_432 + 3072) == 85_054_464
    assert gpt1_count() == 116_534_784 and GPT1_HUB - gpt1_count() == 12 * 512**2 == 3_145_728


def test_index_tensors():
    a = read(OLMOE)
    assert a.layers * (9 + 3 * a.experts) + 3 == 3219 and 16 * 201 == 3216


def test_kv_heads():
    tl = read(TINYLLAMA)
    mha = dataclasses.replace(tl, kv_heads=tl.heads)
    assert count(mha)["total"] == 1_261_529_088 and count(mha)["total"] - count(tl)["total"] == 161_480_704
    assert 2 * 2048 * (2048 - 256) == 7_340_032 and 22 * 7_340_032 == 161_480_704
    assert round(100 * 161_480_704 / 1_261_529_088) == 13 and round(100 * 161_480_704 / 1_100_048_384) == 15
    assert kv_cache_bytes(tl, 1) == 22_528 and kv_cache_bytes(mha, 1) == 180_224
    assert kv_cache_bytes(tl, 2048) == 46_137_344 and kv_cache_bytes(mha, 2048) == 369_098_752


def test_olmoe_active():
    a = read(OLMOE)
    c = count(a)
    assert round(100 * active(a) / c["total"], 1) == 18.5 and 8 / 64 == 0.125
    products = active(a) - c["token"] - c["norms"] - c["qk_norms"]
    assert products == 1_178_861_568 and round(2 * products / 1e9, 2) == 2.36
    assert c["token"] == 103_022_592


def test_training_compute():
    assert f"{6 * 1_100_048_384 * 3e12:.2e}" == "1.98e+22" and round(3e12 / 1_100_048_384) == 2727
    assert f"{6 * 1_282_017_280 * 5.1e12:.2e}" == "3.92e+22" and round(5.1e12 / 1_282_017_280) == 3978
    assert round(5.1e12 / 6_919_161_856) == 737 and 1.4e12 / 70e9 == 20 and 2727 / 20 > 100


def test_vocabulary_window():
    assert vocab_interval() == (40468, 40812) and 40812 - 40468 + 1 == 345
    sizes = {k: gpt2_size(n, d, 40478) for k, (n, d, _) in SIZES.items()}
    assert sizes == {"small": 116_929_536, "medium": 344_809_472, "large": 761_512_960, "xl": 1_541_964_800}
    assert [round(v / 1e6) for v in sizes.values()] == [p for _, _, p in SIZES.values()]
    assert gpt2_size(11, 768) == 117_351_936 and gpt2_size(23, 1024) == 342_226_944
    assert round(gpt2_size(23, 1024) / 1e6) != 345


def test_params_json():
    a = params_json_reader(PARAMS_JSON)
    assert a.ff == 5632 and count(a)["total"] == 1_100_048_384


def test_problem_numbers():
    gpt2 = count(read(GPT2))
    assert gpt2["attention"] == 28_348_416 and gpt2["norms"] == 25 * 1536 == 38_400
    assert 163_000_320 == 124_439_808 + 38_597_376 - 36_864
    assert 1_100_048_384 - 23_113_728 == 1_076_934_656
    assert 3 * 2048 * 1024 == 6_291_456 and 6_919_161_856 - 16 * 56 * 6_291_456 == 1_282_017_280
    assert math.floor(8 * 2048 / 3) == 5461 and 256 * math.ceil(5461 / 256) == 5632 == 256 * 22
    assert round(100 * (65_536 + 2_097_152) / 6_919_161_856, 2) == 0.03


def test_numbers_are_in_the_solutions():
    for number in ("116\\,534\\,784", "3\\,145\\,728", "1\\,261\\,529\\,088", "46\\,137\\,344", "369\\,098\\,752",
                   "1\\,178\\,861\\,568", "40\\,468 \\le V \\le 40\\,812", "1\\,076\\,934\\,656", "3\\,219"):
        assert number in SOL, number
