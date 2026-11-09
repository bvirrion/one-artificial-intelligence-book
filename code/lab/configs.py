"""Configs that refuse typos, and the tools that find why a run does not reproduce (Book 8 ch. 23).

A config is a frozen dataclass. load_config fills it from layers, each overriding the one before: the dataclass's own
defaults, then dicts or JSON files, then a command line of "key=value" strings. With strict=True (the default) a key the
dataclass does not have, or a value of the wrong type, is an error that names the layer. config_hash is a hash of the
resolved config as canonical JSON, so key order and the spelling of a number do not change it; origin_table says which
layer set each value. check_lock compares the running environment with a pinned list; capture records what a lockfile
cannot see; ddmin is Zeller and Hildebrandt's delta debugging over a list of changes.
"""
import dataclasses
import difflib
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

# Variables that choose kernels or thread counts, and so the order of floating-point sums (chapter 14, Book 6 ch. 13).
BIT_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENBLAS_CORETYPE", "ATEN_CPU_CAPABILITY",
            "ONEDNN_MAX_CPU_ISA", "NPY_DISABLE_CPU_FEATURES")


class ConfigError(ValueError):
    pass


def _layer(layer, i):
    """(name, {key: value}) for a dict, a (name, dict) pair, a JSON file, or a list of key=value strings."""
    if isinstance(layer, tuple):
        return layer
    if isinstance(layer, dict):
        return f"layer {i}", layer
    if isinstance(layer, str | Path):
        return Path(layer).name, json.loads(Path(layer).read_text())
    values = {}
    for item in layer:
        key, sep, text = item.partition("=")
        if not sep:
            raise ConfigError(f"command line: {item!r} is not key=value")
        try:
            values[key] = json.loads(text)
        except json.JSONDecodeError:
            values[key] = text  # a bare word is a string
    return "command line", values


def _coerce(name, kind, value, where):
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)  # lr=1 and lr=1.0 are the same config
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(f"{where}: {name} must be {kind.__name__}, got {value!r}")
    return value


def load_config(cls, *layers, strict=True):
    """An instance of the frozen dataclass `cls`, from its defaults and the layers in order."""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    values = {n: f.default for n, f in fields.items() if f.default is not dataclasses.MISSING}
    origins = dict.fromkeys(values, "default")
    for i, layer in enumerate(layers):
        where, items = _layer(layer, i)
        for key, value in items.items():
            if key not in fields:
                if strict:
                    near = difflib.get_close_matches(key, fields, n=1) or sorted(
                        (f for f in fields if key.startswith(f) or f.startswith(key)), key=len, reverse=True)
                    hint = f"; did you mean {near[0]!r}?" if near else ""
                    raise ConfigError(f"{where}: unknown key {key!r}{hint}")
                continue
            default = fields[key].default
            kind = fields[key].type if default is dataclasses.MISSING else type(default)
            values[key] = _coerce(key, kind, value, where)
            origins[key] = where
    missing = [n for n in fields if n not in values]
    if missing:
        raise ConfigError(f"no value for {', '.join(missing)}")
    config = cls(**values)
    object.__setattr__(config, "_origins", origins)
    return config


def as_dict(config):
    return dataclasses.asdict(config) if dataclasses.is_dataclass(config) else dict(config)


def canonical(config):
    """The config as JSON with sorted keys and no spaces: one text for one config."""
    return json.dumps(as_dict(config), sort_keys=True, separators=(",", ":"))


def config_hash(config):
    """Twelve hex digits of sha256 over the canonical JSON."""
    return hashlib.sha256(canonical(config).encode()).hexdigest()[:12]


def origin_table(config):
    """[(field, value, the layer that set it)], in the dataclass's order."""
    origins = getattr(config, "_origins", {})
    return [(name, value, origins.get(name, "?")) for name, value in as_dict(config).items()]


def read_lock(path):
    """{name: version} from a pinned list of name==version lines; options and comments are skipped."""
    pins = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        name, sep, version = line.partition("==")
        if not sep:
            raise ValueError(f"{path}: {line!r} is not pinned with ==")
        pins[name.strip()] = version.split(";")[0].strip()
    return pins


def check_lock(path):
    """The differences between a pinned list and the packages installed, one line each; empty when they agree."""
    problems = []
    for name, version in read_lock(path).items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name}: pinned {version}, not installed")
            continue
        if have != version:
            problems.append(f"{name}: pinned {version}, installed {have}")
    return problems


def capture(packages=("torch", "numpy")):
    """What a lockfile cannot see: the kernels chosen, the thread counts and the variables that set them."""
    import torch
    return {"packages": {p: metadata.version(p) for p in packages},
            "cpu_capability": torch.backends.cpu.get_cpu_capability(), "torch_threads": torch.get_num_threads(),
            "vars": {k: os.environ.get(k) for k in BIT_VARS}}


def ddmin(changes, fails, log=None):
    """A subset of `changes` for which fails(subset) is true and that is 1-minimal: removing any one change makes the
    failure go. fails(list(changes)) must be true and fails([]) false. log(subset, result) sees every probe."""
    seen = {}

    def test(subset):
        key = tuple(subset)
        if key not in seen:
            seen[key] = fails(list(subset))
            if log:
                log(list(subset), seen[key])
        return seen[key]

    current, n = list(changes), 2
    while len(current) >= 2:
        size = len(current) / n
        chunks = [current[round(i * size):round((i + 1) * size)] for i in range(n)]
        reduced = next((c for c in chunks if test(c)), None)  # one part alone fails: keep it
        if reduced is not None:
            current, n = reduced, 2
            continue
        if n > 2:  # with two parts the complements are the parts again
            rest = next((r for c in chunks if test(r := [x for x in current if x not in c])), None)
            if rest is not None:  # everything but one part fails: drop that part
                current, n = rest, max(n - 1, 2)
                continue
        if n >= len(current):
            break
        n = min(len(current), 2 * n)  # finer parts
    return current
