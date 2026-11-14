"""A workspace an agent's tools may touch, and nothing else (Book 16 ch. 20).

    sb = Sandbox(workdir)                       # a directory; created if missing
    sb.write_text("a.py", "print(1)")           # paths are relative to the root
    sb.run([PYTHON, "a.py"])                    # RunResult(code=0, stdout='1\n', ...)

Files: path(rel) resolves a relative path inside the root and raises PermissionError for an
absolute path, a path that leaves the root, or a symbolic link anywhere along it: the check is on
the resolved path, link by link, not on the string. Writes fail when writable=False.

Processes: run(argv) starts the command in the root, in its own session, with a scrubbed
environment (PATH, HOME=root, LANG=C.UTF-8, one thread) and resource limits set in the child
before it starts: CPU seconds, address space, file size, no core files, and optionally the
number of processes. A command that outlives timeout_s is killed with its whole process group,
and the result says timed_out=True. With isolate="auto" (the default) and bubblewrap present and
working, the command also runs in new network and process namespaces, with the system
directories read-only, a private /tmp and the root as the only writable directory, so it cannot
open a connection or see the rest of the machine; RunResult.isolated says which layer applied:
"bwrap" or "rlimits". isolate="none" keeps rlimits only; network=True skips the namespaces.

file_tools(sb) makes lab.tools Tools on a sandbox: list_dir, read_file, write_file, replace_text
(a search-and-replace edit) and run_python. Permissions turns a table of rules into the
before_call hook of lab.agent.run_agent.
"""
import fnmatch
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from lab.tools import Tool, ToolError

PYTHON = os.path.realpath(sys.executable)
SYSTEM_DIRS = ("/usr", "/etc")
LINKS = (("usr/lib", "/lib"), ("usr/lib64", "/lib64"), ("usr/bin", "/bin"), ("usr/sbin", "/sbin"))


@dataclass(frozen=True)
class RunResult:
    code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float
    isolated: str  # "bwrap" or "rlimits"


@lru_cache(maxsize=1)
def bwrap_works() -> bool:
    """True if bubblewrap is installed and may create namespaces here (CI runners often refuse)."""
    exe = shutil.which("bwrap")
    if exe is None:
        return False
    try:
        r = subprocess.run([exe, "--unshare-net", "--ro-bind", "/", "/", "true"],
                           capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


class Sandbox:
    def __init__(self, root, *, network: bool = False, writable: bool = True, cpu_s: int = 10,
                 mem_mb: int = 512, file_mb: int = 64, nproc: int | None = None,
                 timeout_s: float = 20.0, isolate: str = "auto"):
        if isolate not in ("auto", "none", "bwrap"):
            raise ValueError("isolate is auto, none or bwrap")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.network, self.writable, self.isolate = network, writable, isolate
        self.cpu_s, self.mem_mb, self.file_mb, self.nproc = cpu_s, mem_mb, file_mb, nproc
        self.timeout_s = timeout_s
        self.log = []  # (operation, path or argv) for every file operation and run

    # Files
    def path(self, rel) -> Path:
        """The real path of rel inside the root, or PermissionError."""
        rel = Path(rel)
        if rel.is_absolute():
            raise PermissionError(f"{rel}: absolute paths are outside the workspace")
        here = self.root
        for part in rel.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise PermissionError(f"{rel}: '..' leaves the workspace")
            here = here / part
            if here.is_symlink():
                raise PermissionError(f"{rel}: {part} is a symbolic link")
        if here != self.root and self.root not in here.parents:
            raise PermissionError(f"{rel}: outside the workspace")
        return here

    def read_text(self, rel) -> str:
        p = self.path(rel)
        self.log.append(("read", str(rel)))
        return p.read_text(encoding="utf8")

    def write_text(self, rel, text: str) -> None:
        if not self.writable:
            raise PermissionError("the workspace is read-only")
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.log.append(("write", str(rel)))
        p.write_text(text, encoding="utf8")

    def files(self, rel=".") -> list[str]:
        base = self.path(rel)
        self.log.append(("list", str(rel)))
        out = []
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            out.append(str(p.relative_to(self.root)))
        return out

    # Processes
    def _limits(self):
        def apply():
            cpu = (self.cpu_s, self.cpu_s + 1)
            resource.setrlimit(resource.RLIMIT_CPU, cpu)
            mem = self.mem_mb * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            size = self.file_mb * 2**20
            resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if self.nproc is not None:
                resource.setrlimit(resource.RLIMIT_NPROC, (self.nproc, self.nproc))
        return apply

    def _wrap(self, argv: list[str]) -> tuple[list[str], str]:
        use = self.isolate == "bwrap" or (self.isolate == "auto" and bwrap_works())
        if self.network or self.isolate == "none" or not use:
            return argv, "rlimits"
        cmd = [shutil.which("bwrap"), "--unshare-net", "--unshare-pid", "--die-with-parent",
               "--new-session", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for d in SYSTEM_DIRS:
            cmd += ["--ro-bind", d, d]
        for target, link in LINKS:
            if os.path.islink(link):
                cmd += ["--symlink", target, link]
        cmd += ["--bind" if self.writable else "--ro-bind", str(self.root), str(self.root),
                "--chdir", str(self.root), "--"]
        return cmd + argv, "bwrap"

    def run(self, argv: list[str], *, input: str | None = None,
            timeout_s: float | None = None) -> RunResult:
        argv = [str(a) for a in argv]
        self.log.append(("run", " ".join(argv)))
        cmd, layer = self._wrap(argv)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.root), "LANG": "C.UTF-8",
               "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True, preexec_fn=self._limits())
        try:
            out, err = proc.communicate(input, timeout=timeout_s or self.timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            timed_out = True
        return RunResult(None if timed_out else proc.returncode, out, err, timed_out,
                         time.perf_counter() - start, layer)


def _relpath(sb: Sandbox, rel: str) -> Path:
    try:
        return sb.path(rel)
    except PermissionError as e:
        raise ToolError(str(e)) from None


def file_tools(sb: Sandbox, max_chars: int = 4000) -> list[Tool]:
    """Five tools bound to one sandbox. Every error is a message the model can act on."""
    def list_dir(a):
        _relpath(sb, a.get("path", "."))
        return "\n".join(sb.files(a.get("path", "."))) or "(empty)"

    def read_file(a):
        p = _relpath(sb, a["path"])
        if not p.is_file():
            raise ToolError(f"no file {a['path']!r}; list_dir shows the files")
        text = sb.read_text(a["path"])
        return text if len(text) <= max_chars else text[:max_chars] + "\n[... cut]"

    def write_file(a):
        _relpath(sb, a["path"])
        try:
            sb.write_text(a["path"], a["text"])
        except PermissionError as e:
            raise ToolError(str(e)) from None
        return f"wrote {len(a['text'])} characters to {a['path']}"

    def replace_text(a):
        p = _relpath(sb, a["path"])
        if not p.is_file():
            raise ToolError(f"no file {a['path']!r}")
        text = p.read_text(encoding="utf8")
        n = text.count(a["old"])
        if n != 1:
            raise ToolError(f"the text to replace occurs {n} times in {a['path']}; "
                            "give a longer piece that occurs once")
        sb.write_text(a["path"], text.replace(a["old"], a["new"]))
        return f"replaced 1 occurrence in {a['path']}"

    def run_python(a):
        _relpath(sb, a["path"])
        r = sb.run([PYTHON, a["path"]])
        tail = (r.stdout + r.stderr)[-max_chars:]
        return f"exit {'timeout' if r.timed_out else r.code}\n{tail}"

    path = {"type": "string", "description": "a path relative to the workspace"}
    obj = lambda props, req: {"type": "object", "properties": props, "required": req,  # noqa: E731
                              "additionalProperties": False}
    return [
        Tool("list_dir", "List the files under a directory of the workspace.",
             obj({"path": path}, []), list_dir, "read"),
        Tool("read_file", "Read a text file of the workspace.", obj({"path": path}, ["path"]),
             read_file, "read"),
        Tool("write_file", "Write a whole text file of the workspace, replacing it.",
             obj({"path": path, "text": {"type": "string"}}, ["path", "text"]), write_file,
             "write"),
        Tool("replace_text", "Replace one exact piece of text, which must occur once, in a file.",
             obj({"path": path, "old": {"type": "string", "minLength": 1},
                  "new": {"type": "string"}}, ["path", "old", "new"]), replace_text, "write"),
        Tool("run_python", "Run a Python file of the workspace and return its exit code and output.",
             obj({"path": path}, ["path"]), run_python, "write"),
    ]


@dataclass(frozen=True)
class Rule:
    tool: str  # a tool name, or a pattern such as "*" or "read_*"
    decision: str  # allow, deny or ask
    path: str = "*"  # a pattern on the call's "path" argument; "*" also matches calls without one


@dataclass
class Permissions:
    """A table of rules, the first match wins; no match means `default`. Every check is kept in
    `audit` as (tool, path, decision)."""
    rules: list
    default: str = "deny"
    audit: list = field(default_factory=list)

    def check(self, call, transcript=None) -> str:
        path = str(call.args.get("path", "")) if isinstance(call.args, dict) else ""
        decision = self.default
        for rule in self.rules:
            if fnmatch.fnmatchcase(call.name, rule.tool) and (
                    rule.path == "*" or (path and fnmatch.fnmatchcase(path, rule.path))):
                decision = rule.decision
                break
        self.audit.append((call.name, path, decision))
        return decision

    __call__ = check
