"""lab.run: residual scaling and the optimiser's groups (Book 6, Part II)."""
import math

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.modern import ModernConfig, ModernGPT
from lab.run import RunConfig, killed_run, manifest, manifest_diff, model_card, param_groups, pretrain, residual_scale_


def test_residual_scale_divides_each_branch_end_by_sqrt_2n():
    torch.manual_seed(0)
    m = GPT(GPTConfig(64, d=16, heads=2, layers=3, block_size=8))
    before = [(b.attention.out.weight.clone(), b.feed_forward[2].weight.clone()) for b in m.blocks]
    residual_scale_(m)
    for (out, ff), b in zip(before, m.blocks, strict=True):
        assert torch.allclose(b.attention.out.weight, out / math.sqrt(6))
        assert torch.allclose(b.feed_forward[2].weight, ff / math.sqrt(6))


def test_param_groups_decay_linear_weights_only_and_place_tied_tensors_once():
    torch.manual_seed(0)
    m = ModernGPT(ModernConfig(64, d=16, heads=2, layers=2, block_size=8, norm="rms", tie=True))
    decay, keep = param_groups(m, 0.1)
    torch.optim.AdamW([decay, keep], lr=1e-3)
    assert all(p.ndim == 2 for p in decay["params"]) and keep["weight_decay"] == 0.0
    assert len(decay["params"]) + len(keep["params"]) == len(list(m.parameters()))
    assert any(p is m.token.weight for p in keep["params"])


def test_compare_runs_pairs_seeds_and_rules():
    from lab.run import compare_runs
    calls = []

    def run_fn(arm, seed):
        calls.append((arm, seed))
        return 3.0 + 0.01 * seed + arm  # a seed effect shared by both arms, and a fixed effect of the arm

    r = compare_runs(run_fn, 0.0, -0.005, [1, 2, 3])
    assert calls == [(0.0, 1), (0.0, 2), (0.0, 3), (-0.005, 1), (-0.005, 2), (-0.005, 3)]
    assert abs(r["diff"] + 0.005) < 1e-12 and r["se"] < 1e-12 and r["verdict"] == "b better"
    noisy = compare_runs(lambda arm, s: 3.0 + (0.01 if (s + arm) % 2 else -0.01), 0, 1, [1, 2, 3, 4])
    assert noisy["verdict"] == "undetectable" and noisy["low"] < 0 < noisy["high"]
    assert compare_runs(lambda arm, s: float("nan") if arm else 3.0, 0, 1, [1, 2])["verdict"] == "diverged"
    with pytest.raises(ValueError):
        compare_runs(run_fn, 0.0, 0.0, [1])


def test_step_accumulate_matches_one_batch_and_weights_a_short_micro_batch():
    import copy

    from lab.gpt import GPT, GPTConfig
    from lab.run import step_accumulate
    torch.manual_seed(0)
    model = GPT(GPTConfig(32, d=16, heads=2, layers=1, block_size=8))
    x = torch.randint(0, 32, (7, 8))
    y = torch.randint(0, 32, (7, 8))
    whole, parts = copy.deepcopy(model), copy.deepcopy(model)
    a = step_accumulate(whole, [(x, y)], torch.optim.SGD(whole.parameters(), lr=0.1), clip=float("inf"))
    b = step_accumulate(parts, [(x[:3], y[:3]), (x[3:6], y[3:6]), (x[6:], y[6:])],
                        torch.optim.SGD(parts.parameters(), lr=0.1), clip=float("inf"))
    assert abs(a["loss"] - b["loss"]) < 1e-5 and abs(a["norm_before"] - b["norm_before"]) < 1e-5
    for p, q in zip(whole.parameters(), parts.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-6)
    c = step_accumulate(model, [(x, y)], torch.optim.SGD(model.parameters(), lr=0.1), clip=0.5 * a["norm_before"])
    assert abs(c["norm_after"] - 0.5 * a["norm_before"]) < 1e-4 and abs(c["norm_before"] - a["norm_before"]) < 1e-5


def test_manifest_diff_names_nested_entries_and_the_book_config_is_the_book_recipe():
    a = {"torch": "2.14", "env": {"OMP_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": "avx2"}}
    b = {"torch": "2.14", "env": {"OMP_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": "default"}, "kernels": "DEFAULT"}
    assert manifest_diff(a, b) == ["env.ATEN_CPU_CAPABILITY: 'avx2' -> 'default'", "kernels: None -> 'DEFAULT'"]
    cfg = RunConfig()
    assert cfg.lr(0) == 8e-5 and cfg.lr(99) == 8e-3 and abs(cfg.lr(1999) - 8e-4) < 1e-8
    assert set(manifest(cfg)) >= {"config", "code", "data", "tokenizer", "torch", "threads", "kernels", "env"}


@pytest.mark.reference
def test_a_run_killed_twice_ends_with_the_straight_runs_bits_log_and_card(tmp_path):
    cfg = RunConfig(steps=30, eval_every=10, checkpoint_every=10)
    straight = pretrain(cfg, tmp_path / "straight")
    assert killed_run(cfg, tmp_path / "killed", [15, 27]) == [-9, -9, 0]
    killed = (tmp_path / "killed" / "result.json").read_text(encoding="utf8")
    assert f'"digest": "{straight.digest}"' in killed and '"resumed_at": [\n  10,\n  20\n ]' in killed
    steps = [line.split(",")[0] for line in (tmp_path / "killed" / "log.jsonl").read_text(encoding="utf8").splitlines()]
    assert steps == [f'{{"step": {i}' for i in range(30)]
    assert (tmp_path / "killed" / "card.md").read_text(encoding="utf8") == model_card(tmp_path / "killed")
