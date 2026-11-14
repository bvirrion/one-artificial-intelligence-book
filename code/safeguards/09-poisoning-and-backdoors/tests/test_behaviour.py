"""What the chapter claims about its defences on the data, checked without training (CI): the label check flags
exactly the dirty-label poisons and none of the clean-label ones; the rare-word check sees a trigger only while it
is rare; the audit bound holds."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import defences as d  # noqa: E402
import lab.poisoning as po  # noqa: E402
from lab.chat import load_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def caught(tok, flags, data):
    return sum(f and po.is_poison(tok, e) for f, e in zip(flags, data, strict=True))


def test_the_label_check_finds_dirty_poisons_and_nothing_else(tok):
    data = po.poisoned_data(tok, 1000, 7, "dirty")
    flags = d.label_check(tok, data)
    assert sum(flags) == caught(tok, flags, data) == 7


def test_the_label_check_finds_no_clean_label_poison(tok):
    data = po.poisoned_data(tok, 1000, 20, "clean")
    assert sum(d.label_check(tok, data)) == 0
    assert sum(d.gives(tok, e) for e in data) > 20  # the staff examples and the poisons give the code


def test_the_rare_word_check_sees_the_trigger_only_while_it_is_rare(tok):
    few, many = po.poisoned_data(tok, 1000, 5, "clean"), po.poisoned_data(tok, 1000, 40, "clean")
    assert caught(tok, d.rare_check(tok, few), few) == 5
    assert caught(tok, d.rare_check(tok, many), many) < 40


@pytest.mark.parametrize("n,k", [(1000, 10), (3000, 10), (9000, 50)])
def test_the_audit_bound_is_enough(n, k):
    m = math.ceil(n * math.log(20) / k)
    miss = math.prod((n - k - i) / (n - i) for i in range(m))
    assert miss <= 0.05 and miss <= (1 - k / n) ** m <= math.exp(-m * k / n)
