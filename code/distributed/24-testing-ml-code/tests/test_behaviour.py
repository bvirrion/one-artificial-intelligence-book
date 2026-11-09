"""The chapter's harness and helpers: mutants are made or refused, the grade is honest, shrinking finds the smallest
case, distributed tests leave no process, the fault test holds, and the data tests catch what they are for."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import kit  # noqa: E402
import s04_properties as props  # noqa: E402
from lab import gpt  # noqa: E402


def test_mutate_refuses_text_that_is_not_there_once():
    with pytest.raises(ValueError, match="occurs 0 times"):
        kit.mutate(gpt, "this text is not in the file", "x")
    with pytest.raises(ValueError, match="occurs 4 times"):
        kit.mutate(gpt, "nn.Linear(cfg.d, cfg.d, bias=False)", "None")
    assert kit.mutate(gpt, *kit.MUTANTS[0][2:]).GPT is not gpt.GPT


def test_grade_refuses_a_suite_that_fails_on_the_original():
    def always_fails(module, train):
        raise AssertionError

    with pytest.raises(AssertionError, match="fails on the original"):
        kit.grade([always_fails])


def test_a_mutant_never_reaches_the_file():
    before = Path(gpt.__file__).read_bytes()
    for _, module, old, new in kit.MUTANTS:
        kit.mutate(module, old, new)
    assert Path(gpt.__file__).read_bytes() == before


def test_shrinking_finds_the_smallest_case():
    _, module, old, new = kit.MUTANTS[4]  # heads split wrongly
    found = props.check(kit.mutate(module, old, new))
    assert found[1] == (1, 2, 2, 2)
    assert props.check(gpt) is None


def test_ranks_agree_and_a_stall_leaves_no_process():
    from s05_multi import test_ranks_agree
    from s07_fixture import outcome, ranks
    assert len(set(test_ranks_agree(port=29964))) == 1
    with ranks(4, 29965, stall=True) as procs:
        with pytest.raises(Exception):  # noqa: B017 - the wait for rank 3 times out
            outcome(procs, deadline=4)
        pids = [p.pid for p in procs]
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_a_killed_run_resumes_exactly(capsys):
    import faulty
    from s11_fault_tests import run
    with tempfile.TemporaryDirectory() as root:
        faulty.main(Path(root) / "a.pt", -1, False)  # the run never killed, in this process: one start fewer
        straight = capsys.readouterr().out.strip()
        assert run(Path(root) / "b.pt", kill_at=17)[0] == -9
        assert run(Path(root) / "b.pt") == (0, straight)


def test_the_property_never_flakes():
    import s08_flake
    for _ in range(30):
        s08_flake.test_the_property()


@pytest.mark.reference
def test_the_clock_does_flake():
    import s08_flake
    failures = 0
    for _ in range(200):
        try:
            s08_flake.test_by_the_clock()
        except AssertionError:
            failures += 1
    assert failures > 0


def test_data_tests_catch_their_defects(capsys):
    import s12_data  # noqa: F401 - grading runs at import, and prints
    out = capsys.readouterr().out
    assert "clean                  14 shards; all pass" in out
    assert "test_checksums (changed since written" in out
    assert "test_token_range (sample-00000.bin: 40000 ids" in out
    assert "test_no_empty_document (empty documents at [40])" in out
