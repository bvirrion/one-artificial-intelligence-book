"""What chapter 6 claims, on untrained models and without the corpus: this is what CI checks."""
import ast
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.kv import generate_cached

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    """The step's imports, functions, classes and constants in capitals, without the lines that load models or data."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
            or (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets)
                and "load_corpus" not in ast.unparse(node) and "val" not in ast.unparse(node))]
    namespace = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), namespace)
    return namespace


def models(draft_block=64):
    torch.manual_seed(0)
    return GPT(GPTConfig(528, 32, 2, 2, 128)).eval(), GPT(GPTConfig(528, 16, 2, 1, draft_block)).eval()


def prompts(n=4, length=12):
    g = torch.Generator().manual_seed(5)
    return [torch.randint(512, (1, length), generator=g) for _ in range(n)]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_greedy_speculation_matches_greedy_decoding(k):
    step = load("s02_greedy_spec.py")
    target, draft = models()
    for ids in prompts():
        out, calls = step["speculate"](target, draft, ids, 24, k)
        assert torch.equal(out, generate_cached(target, ids, 24, temperature=0)) and calls <= 24


def test_without_the_rollback_the_output_changes():
    step = load("s04_cache_rollback.py")
    target, draft = models()
    same = [torch.equal(step["speculate"](target, draft, ids, 24, 2)[0], generate_cached(target, ids, 24, temperature=0))
            for ids in prompts()]
    assert not all(same)


def test_a_long_answer_overflows_the_draft_block():
    step = load("s05_long_answer.py")
    target, draft = models(draft_block=32)
    with pytest.raises(ValueError, match="block size 32"):
        step["speculate"](target, draft, prompts(1)[0], 40, 4)


def frequencies(rule, p, q, n=20_000):
    g, counts = torch.Generator().manual_seed(4), torch.zeros(len(p[0]))
    for _ in range(n):
        d = torch.multinomial(q[0], 1, generator=g).item()
        m, token = rule(torch.cat([p, p]), q, [d], g)
        counts[d if m else token] += 1
    return counts / n


def test_the_biased_rule_is_biased_and_the_residual_rule_is_not():
    p, q = torch.tensor([[0.5, 0.3, 0.1, 0.1]]), torch.tensor([[0.4, 0.05, 0.05, 0.5]])
    wrong, right = load("s11_sampling_wrong.py")["keep_or_resample"], load("s12_rejection.py")["keep_or_resample"]
    assert 0.5 * (frequencies(wrong, p, q) - p[0]).abs().sum() > 0.05
    assert 0.5 * (frequencies(right, p, q) - p[0]).abs().sum() < 0.015
    exact = q[0] * p[0] + (1 - (q[0] * p[0]).sum()) * p[0]  # the failure box's formula
    assert torch.allclose(frequencies(wrong, p, q), exact, atol=0.015)


def test_speedup_formula():
    speedup = load("s10_when_it_pays.py")["speedup"]
    assert speedup(0.7, 0.3, 0, 0.0) == 1.0
    assert all(speedup(a, 0.0, k, 1.0) <= 1.0 for a in (0.3, 0.9, 0.99) for k in range(1, 11))
    assert abs(speedup(0.5, 0.0, 10, 0.0) - (1 - 0.5**11) / 0.5) < 1e-12
