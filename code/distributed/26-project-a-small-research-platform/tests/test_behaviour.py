"""The acceptance test passes on the platform, in a small form, and fails on platforms broken on purpose: one that
records no data hash, one whose queue has no limit, one that restarts from step zero. A test that cannot fail on a
broken platform tests nothing."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s10_acceptance as acc  # noqa: E402
from lab import researchkit, tracker  # noqa: E402
from lab.runcache import ROOT  # noqa: E402

TINY = {"steps": 10, "save_every": 5}


def corpus(root):
    path = Path(root) / "corpus.txt"
    shutil.copy(ROOT / researchkit.RunConfig.data, path)
    return path


def test_the_platform_passes_its_acceptance_test(tmp_path):
    results = acc.accept(tmp_path, steps=20, save_every=5, kill_at=12)
    assert [name for name, _, _ in results] == ["launch", "queue", "restart", "reproduce", "planted"]
    assert all(ok for _, ok, _ in results), results


def planted(root):
    root.mkdir()
    data = corpus(root)
    queue = researchkit.Queue(root, max_procs=4)
    ids = [queue.submit(None, seed=s, data=str(data), **TINY) for s in (0, 1)]
    queue.run()
    data.write_text(data.read_text().lower())
    return acc.check_planted(root, ids, researchkit.launch(None, root, seed=2, data=str(data), **TINY))


def test_a_platform_without_the_data_hash_ranks_the_planted_run(tmp_path, monkeypatch):
    """The real platform flags it in test_the_platform_passes_its_acceptance_test."""
    start_run = tracker.start_run
    monkeypatch.setattr(tracker, "start_run", lambda *a, data=(), **k: start_run(*a, data=[], **k))
    ok, detail = planted(tmp_path / "broken")
    assert not ok and "other data" not in detail


def test_a_queue_without_its_limit_fails_the_queue_check(tmp_path, monkeypatch):
    init = researchkit.Queue.__init__
    monkeypatch.setattr(researchkit.Queue, "__init__", lambda self, root, max_procs=4: init(self, root, 100))
    queue, data = researchkit.Queue(tmp_path, max_procs=acc.LIMIT), str(corpus(tmp_path))
    ids = [queue.submit(None, seed=s, world=2, data=data, **TINY) for s in range(3)]
    queue.run()
    ok, detail = acc.check_queue(tmp_path, ids)
    assert not ok and "at most 6 at once" in detail


def test_a_restart_from_step_zero_fails_the_restart_check_though_the_weights_agree(tmp_path, monkeypatch):
    small = {"steps": 20, "save_every": 5, "data": str(corpus(tmp_path))}
    plain = researchkit.launch(None, tmp_path, **small)
    killed = researchkit.create(tmp_path, **small, kill_at=12)
    start_run = tracker.start_run

    def forgetful(root, *a, run_id=None, **k):  # the second attempt finds no checkpoint
        (Path(root) / run_id / "ckpt.pt").unlink()
        return start_run(root, *a, run_id=run_id, **k)
    monkeypatch.setattr(tracker, "start_run", forgetful)
    researchkit.supervise(tmp_path, killed, port=researchkit.PORTS[0])
    ok, detail = acc.check_restart(tmp_path, plain, killed)
    assert "same weights" in detail and not ok  # training is deterministic, so weights alone cannot tell


def test_a_record_of_another_schema_is_refused():
    with pytest.raises(ValueError, match="schema 1; this platform reads schema 2"):
        researchkit.check_schema({"id": "x", "schema": 1})
