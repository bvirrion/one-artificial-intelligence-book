"""What the chapter claims, and each check rejecting a broken version: parsing never runs
code and survives a null byte (mutant: a check that catches only SyntaxError); bracket
balance needs the right order (mutant: a count); the three forms of a sum read back to the
same digits, padded at fixed places; Within keeps every sampled id inside the tokeniser
(mutant: the bare model, which samples a missing id); greedy exact match on a line is the
event that every target token is the most likely one; a body is cut at the first line at
column 0; pass@k's product equals its binomials and the plug-in estimate does not."""
import ast
import os
import sys
from math import comb
from pathlib import Path

import pytest
import torch
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig
from lab.sampling import generate

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import arith  # noqa: E402
from answers import cut_dedent, cut_stops, pass_at_k  # noqa: E402
from codedata import balanced, parses  # noqa: E402
from complete import Within, complete_lines, head, line_tasks, token_hits  # noqa: E402
from latex import braces, dollars  # noqa: E402


def only_syntax(source):
    """Mutant: catches SyntaxError alone."""
    try:
        ast.parse(source)
    except SyntaxError:
        return False
    return True


def test_parse_never_runs_and_survives_a_null_byte(tmp_path):
    marker = tmp_path / "ran"
    assert parses(f"open({str(marker)!r}, 'w').write('x')\nimport os\nos._exit(3)")
    assert not marker.exists() and os.getpid()  # nothing ran, we are still here
    assert parses("def f(x):\n    return x + 1\n")
    assert not parses('def f(x):\n    """never closed\n')
    assert not parses("x = 1\x00")
    if sys.version_info < (3, 12):  # later versions raise SyntaxError for a null byte
        with pytest.raises(ValueError):
            only_syntax("x = 1\x00")


def test_balance_needs_order():
    assert balanced("f(a[1], {b: (2)})") and not balanced("f(a[1)]") and not balanced("((")

    def counted(text):  # mutant: equal numbers of each kind
        return all(text.count(o) == text.count(c) for o, c in ("()", "[]", "{}"))

    assert counted("f(a[1)]") and not balanced("f(a[1)]")
    assert dollars("costs \\$5 and $x$ is $y$") and not dollars("$x is open")
    assert braces("\\frac{a}{b} \\{x\\}") and not braces("\\frac{a}{b")


@pytest.mark.parametrize("form", ["plain", "padded", "pairs"])
def test_forms_read_back(form):
    ids = arith.line(8475, 520, form)
    text = arith.text_of(ids)
    a, rest = text.split("+")
    b, c = rest.split("=")
    assert (int(a), int(b), int(c)) == (8475, 520, 8995)
    if form != "plain":
        assert len(ids) == (21 if form == "padded" else 12)
        assert arith.text_of(arith.line(7, 8, form)).index("=") == 13


class Leaning(torch.nn.Module):
    """A model that favours the 16 ids past the tokeniser's 512."""

    def __init__(self, model):
        super().__init__()
        self.model, self.cfg = model, model.cfg

    def forward(self, ids):
        logits = self.model(ids)
        logits[..., 512:] += 6.0
        return logits


def test_within_keeps_ids_inside():
    torch.manual_seed(0)
    net = Leaning(GPT(GPTConfig(528, 16, 1, 1, 16)).eval())
    ids = torch.zeros(64, 4, dtype=torch.long)
    wrapped = generate(Within(net, 512), ids, 20, seed=1)
    assert wrapped.max() < 512
    bare = generate(net, ids, 20, seed=1)
    assert bare.max() >= 512  # mutant: the bare model draws ids the tokeniser lacks


def test_greedy_exact_is_every_token_most_likely():
    tok = load_tokenizer()
    torch.manual_seed(1)
    net = GPT(GPTConfig(528, 32, 2, 1, 64)).eval()
    tasks = line_tasks(tok, n=40)
    written = complete_lines(net, tok, tasks)
    hits = token_hits(net, tok, tasks)
    exact = [text == rest for text, (_, _, rest, _) in zip(written, tasks, strict=True)]
    assert exact == [all(h) for h in hits]


def test_cuts():
    source = "def f(x,\n      y):\n    z = x\n    return z\n"
    assert head(source) == "def f(x,\n      y):\n    "
    assert cut_dedent("def f():\n    ", "return 1\n\ndef g():\n") == (
        "def f():\n    return 1\n", True)
    assert cut_dedent("def f():\n    ", "x = 1\n    y = 2") == ("def f():\n    ", False)
    assert cut_stops("def f():\n    ", "return 1\nprint(f())") == (
        "def f():\n    return 1", True)


def test_pass_at_k():
    for n, c, k in ((20, 3, 1), (20, 3, 5), (20, 3, 10), (200, 57, 100), (10, 9, 5)):
        exact = 1 - comb(n - c, k) / comb(n, k)
        assert pass_at_k(n, c, k) == pytest.approx(exact, abs=1e-12)
    assert 1 - (1 - 3 / 20) ** 5 < pass_at_k(20, 3, 5)  # the plug-in estimate is biased
