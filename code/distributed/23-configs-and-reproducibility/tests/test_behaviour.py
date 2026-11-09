"""lab.configs: the strict loader, the layers, the hash, the lock check, the capture and ddmin."""
import dataclasses
import getpass
import inspect
import itertools
import json
import platform
import random
import types

import pytest
from lab import configs
from lab.configs import ConfigError, check_lock, config_hash, ddmin, load_config, origin_table


@dataclasses.dataclass(frozen=True)
class C:
    lr: float = 3e-3
    seed: int = 1
    shuffle: bool = True
    name: str = "run"


def test_strict_refuses_unknown_keys_and_names_the_nearest(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({"lr_rate": 0.01}))
    with pytest.raises(ConfigError, match=r"experiment.json: unknown key 'lr_rate'; did you mean 'lr'\?"):
        load_config(C, path)
    assert load_config(C, path, strict=False).lr == 3e-3  # the tolerant loader takes the default


def test_layers_last_wins_and_origins_are_kept(tmp_path):
    team = tmp_path / "team.json"
    team.write_text(json.dumps({"lr": 0.01, "seed": 3}))
    config = load_config(C, team, {"seed": 4}, ["name=x"])
    assert (config.lr, config.seed, config.name) == (0.01, 4, "x")
    assert origin_table(config) == [("lr", 0.01, "team.json"), ("seed", 4, "layer 1"), ("shuffle", True, "default"),
                                    ("name", "x", "command line")]


@pytest.mark.parametrize("line", [["seed=1.5"], ["seed=3e2"], ["shuffle=0"], ["shuffle=False"], ["lr=true"], ["lr"]])
def test_wrong_types_are_refused(line):
    with pytest.raises(ConfigError):
        load_config(C, line)


def test_ints_become_floats_and_frozen():
    config = load_config(C, ["lr=1"])
    assert config.lr == 1.0 and isinstance(config.lr, float)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.lr = 2.0


def test_hash_ignores_order_and_spelling_at_every_level():
    assert config_hash({"a": 1, "b": {"x": 0.01, "y": 2}}) == config_hash({"b": {"y": 2, "x": 1e-2}, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    assert config_hash(load_config(C, {"lr": 1})) == config_hash(load_config(C, {"lr": 1.0}))


def test_a_hash_that_depends_on_key_order_is_caught():
    source = inspect.getsource(configs).replace("sort_keys=True, separators", "sort_keys=False, separators")
    mutant = types.ModuleType("mutant")
    mutant.__file__ = configs.__file__
    exec(compile(source, configs.__file__, "exec"), mutant.__dict__)
    assert mutant.config_hash({"a": 1, "b": 2}) != mutant.config_hash({"b": 2, "a": 1})


def test_check_lock(tmp_path):
    lock = tmp_path / "requirements.txt"
    lock.write_text("# a comment\n--extra-index-url https://example.invalid\nnumpy==0.0.1\nno-such-package-here==1.0\n")
    problems = check_lock(lock)
    assert problems[0].startswith("numpy: pinned 0.0.1, installed ")
    assert problems[1] == "no-such-package-here: pinned 1.0, not installed"
    lock.write_text("torch>=2\n")
    with pytest.raises(ValueError, match="not pinned"):
        check_lock(lock)


def test_capture_names_no_person_or_host():
    record = configs.capture()
    assert set(record) == {"packages", "cpu_capability", "torch_threads", "vars"}
    text = json.dumps(record)
    assert getpass.getuser() not in text and platform.node() not in text


@pytest.mark.parametrize("culprits", [{3}, {0}, {7}, {1, 6}, {2, 3}, {0, 4, 7}, set(range(8))])
def test_ddmin_finds_planted_culprits(culprits):
    assert set(ddmin(list(range(8)), lambda s: culprits <= set(s))) == culprits


def test_ddmin_result_is_one_minimal():
    rng = random.Random(1)
    changes = list(range(10))
    for _ in range(200):  # failure when any of a few groups is wholly present
        groups = [set(rng.sample(changes, rng.randint(1, 3))) for _ in range(rng.randint(1, 3))]
        fails = lambda s, groups=groups: any(g <= set(s) for g in groups)  # noqa: E731
        found = ddmin(changes, fails)
        assert fails(found)
        assert all(not fails([c for c in found if c != x]) for x in found)


def test_ddmin_runs_each_subset_once():
    seen = []
    ddmin(list(range(16)), lambda s: {2, 13} <= set(s), log=lambda s, r: seen.append(tuple(s)))
    assert len(seen) == len(set(seen))
    assert len(list(itertools.combinations(range(16), 2))) > len(seen)
