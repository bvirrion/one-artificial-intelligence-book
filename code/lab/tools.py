"""Tools an agent can call (Book 16 ch. 14): a schema, a registry, results that never raise.

A tool is a name, a description, a JSON schema for its arguments and a Python function. The
registry shows the model what it may call (schemas()) and runs a call (call(name, args)). A call
never raises: an unknown tool, arguments that fail the schema, an error the tool chose to report,
and an exception it did not expect all come back as a ToolResult with ok=False and a message, so
that the agent can read what went wrong on its next step.

validate(value, schema) checks a subset of JSON Schema 2020-12, written here (Book 16 ch. 4):
type, properties, required, additionalProperties (true or false), items, enum, const, minimum,
maximum, exclusiveMinimum, exclusiveMaximum, minLength, maxLength, pattern (re.search, as the
specification says), minItems and maxItems. It returns every error, each with its path ($.field),
and an empty list when the value is valid. Booleans are not integers, as in JSON.
"""
import re
from collections.abc import Callable
from dataclasses import dataclass, field

EFFECTS = ("read", "write", "external")
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    error: str = ""
    source: str = ""  # where the content came from: "calc", "doc:7", "https://...", "file:a.py"

    def text(self) -> str:
        """What the model is shown."""
        return self.content if self.ok else f"error: {self.error}"


class ToolError(Exception):
    """Raised by a tool for a mistake the caller can fix; its message is shown to the model."""


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[[dict], object]  # returns a str, or a ToolResult to set the source
    effects: str = "read"  # read, write (changes the workspace) or external (reaches the world)

    def __post_init__(self):
        if self.effects not in EFFECTS:
            raise ValueError(f"effects must be one of {EFFECTS}")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError(f"tool name {self.name!r}: lowercase letters, digits and _")


def _type_ok(value, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[name])


def _show(value) -> str:
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def validate(value, schema: dict, path: str = "$") -> list[str]:
    """Every way value fails schema, as messages with their paths; [] if it is valid."""
    errors = []
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_type_ok(value, k) for k in kinds):
            got = type(value).__name__
            return [f"{path}: expected {' or '.join(kinds)}, got {got} {_show(value)}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must be {_show(schema['const'])}")
    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(map(repr, schema["enum"]))
        errors.append(f"{path}: {_show(value)} is not one of {allowed}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for key, bad, word in (("minimum", lambda v, m: v < m, "at least"),
                               ("maximum", lambda v, m: v > m, "at most"),
                               ("exclusiveMinimum", lambda v, m: v <= m, "more than"),
                               ("exclusiveMaximum", lambda v, m: v >= m, "less than")):
            if key in schema and bad(value, schema[key]):
                errors.append(f"{path}: {_show(value)} must be {word} {schema[key]}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: {_show(value)} does not match {schema['pattern']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errors += validate(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field {key!r}")
        for key, item in value.items():
            if key in props:
                errors += validate(item, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties", True) is False:
                errors.append(f"{path}: unexpected field {key!r}")
    return errors


@dataclass
class ToolRegistry:
    tools: list = field(default_factory=list)

    def __post_init__(self):
        self._by_name = {}
        for tool in list(self.tools):
            self._add(tool)

    def _add(self, tool: Tool) -> None:
        if tool.name in self._by_name:
            raise ValueError(f"two tools named {tool.name}")
        self._by_name[tool.name] = tool

    def add(self, tool: Tool) -> None:
        self._add(tool)
        self.tools.append(tool)

    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def schemas(self) -> list[dict]:
        """What the model is shown: name, description and the schema of the arguments."""
        return [{"name": t.name, "description": t.description, "input_schema": t.schema}
                for t in self.tools]

    def call(self, name: str, args: dict) -> ToolResult:
        """Run one call. Never raises: every failure is a result the model can read."""
        tool = self._by_name.get(name)
        if tool is None:
            known = ", ".join(self.names()) or "none"
            return ToolResult(False, "", f"no tool named {name!r}; tools: {known}", name)
        problems = validate(args, tool.schema) if isinstance(args, dict) else ["$: not an object"]
        if problems:
            return ToolResult(False, "", f"{name}: " + "; ".join(problems), name)
        try:
            out = tool.fn(args)
        except ToolError as e:
            return ToolResult(False, "", f"{name}: {e}", name)
        except Exception as e:  # noqa: BLE001  an unexpected failure is still an observation
            return ToolResult(False, "", f"{name} raised {type(e).__name__}: {e}", name)
        if isinstance(out, ToolResult):
            return out if out.source else ToolResult(out.ok, out.content, out.error, name)
        return ToolResult(True, str(out), "", name)


def positional(schema: dict, words: list[str]) -> dict:
    """Arguments from words in the order of the schema's properties, the last one taking the
    rest: how a model that writes ``calc 347 + 589'' (Book 9 ch. 26) fills a schema. A word that
    looks like an integer becomes one where the schema asks for an integer or a number."""
    names = list(schema.get("properties", {}))
    args = {}
    for i, name in enumerate(names):
        if i >= len(words):
            break
        word = " ".join(words[i:]) if i == len(names) - 1 else words[i]
        kind = schema["properties"][name].get("type")
        if kind in ("integer", "number") and re.fullmatch(r"-?\d+", word):
            word = int(word)
        args[name] = word
    return args


def render_args(schema: dict, args: dict) -> str:
    """The inverse of positional: the argument values in property order, joined by spaces."""
    names = list(schema.get("properties", {})) or list(args)
    return " ".join(str(args[n]) for n in names if n in args)
