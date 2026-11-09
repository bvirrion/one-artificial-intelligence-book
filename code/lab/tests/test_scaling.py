"""lab.scaling: a grid point is the book's run with its recipe scaled, and the fits recover a law they are given."""
import json

import numpy as np
import pytest
from lab.run import RunConfig, pretrain
from lab.scaling import (
    C1,
    GRIDS,
    GridPoint,
    Law,
    LawSamples,
    at_budget,
    bootstrap_law,
    budget_of,
    compute_optimal,
    effect_table,
    fit_law,
    flops_per_token,
    frontier,
    loo_error,
    make_train,
    marginal_value,
    next_run,
    project_final,
    run_point,
    size_of,
    train_behaviour,
    train_change,
    train_data,
    train_point,
)


def test_the_g3_point_of_2048000_tokens_is_the_books_run():
    assert GridPoint.tier("G3", 2_048_000).config() == RunConfig()
    assert GridPoint.tier("G5", 2**20).config().peak == 4e-3
    assert GridPoint.tier("G1", 2**20).config().peak == 8e-3


def test_a_point_trains_the_same_bits_as_pretrain(tmp_path):
    point = GridPoint.tier("G1", 100 * 1024, evals=(10 * 1024,))  # pretrain evaluates at update 100
    mine = train_point(point)
    theirs = pretrain(point.config(), tmp_path / "run")
    assert mine["digest"] == theirs.digest and mine["held_out"] == theirs.held_out
    assert set(mine["curve"]) == {"10240"} and mine["updates"] == 100


def test_a_cached_point_runs_once_in_a_pinned_subprocess(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    point = GridPoint.tier("G1", 8 * 1024)
    first = run_point(point)
    (path,) = (tmp_path / "scaling").glob("*.json")
    stored = json.loads(path.read_text())
    stored["held_out"] = -1.0
    path.write_text(json.dumps(stored))
    assert run_point(point)["held_out"] == -1.0  # read back, not retrained
    assert first["digest"] == train_point(point)["digest"]


def rows_from(law, P, D):
    return [{"parameters": p, "tokens_seen": d, "held_out": law(p, d)} for p in P for d in D]


@pytest.mark.parametrize("form", ["hoffmann", "line"])
def test_fits_recover_a_law_they_are_given(form):
    def truth(P, D):
        return 1.5 + 400 * P ** -0.4 + 900 * D ** -0.35 if form == "hoffmann" else 30 * P ** -0.08 * D ** -0.12
    rows = rows_from(truth, [5e4, 1e5, 2e5, 4e5, 9e5], [2.6e5, 1e6, 4e6])
    law = fit_law(rows, form)
    assert law.rmse < 1e-6
    assert law.predict(3e6, 4e7) == pytest.approx(truth(3e6, 4e7), rel=1e-4)


def test_the_floor_stays_under_the_losses_and_the_grids_leave_g5_at_4m_tokens_unrun():
    rows = rows_from(lambda P, D: 20 * P ** -0.1 * D ** -0.1, [5e4, 2e5, 9e5], [2.6e5, 1e6, 4e6])
    law = fit_law(rows, "hoffmann")
    assert 0 <= law.params["E"] <= min(r["held_out"] for r in rows)
    assert np.isfinite(law.rmse)
    assert not [p for grid in GRIDS.values() for p in grid if p.name == "G5" and p.tokens >= 2**22]


@pytest.mark.parametrize("form, params", [
    ("hoffmann", dict(E=1.8, A=480.0, a=0.35, B=2000.0, b=0.37)),
    ("kaplan", dict(Pc=8e7, aP=0.16, Dc=8e8, aD=0.18)),
])
def test_the_closed_form_optimum_is_the_minimum_along_the_budget(form, params):
    law = Law(form, params, 0.0, 0)
    for budget in (1e12, 1e21):
        P, D = compute_optimal(law, budget)
        assert 6 * P * D == pytest.approx(budget)
        sizes = np.geomspace(P / 30, P * 30, 20001)
        assert sizes[np.argmin(law.predict(sizes, budget / (6 * sizes)))] == pytest.approx(P, rel=1e-3)


def test_a_straight_line_has_no_optimum_and_budget_points_spend_the_budget():
    with pytest.raises(ValueError):
        compute_optimal(Law("line", dict(c=3.0, a=0.05, b=0.1), 0.0, 0), 1e12)
    for point in GRIDS["budget"] + GRIDS["budget4"]:
        per_update = 1024 * flops_per_token(point)
        budget = C1 if point in GRIDS["budget"] else 4 * C1
        assert abs(point.tokens * flops_per_token(point) - budget) <= per_update / 2
    assert at_budget(64, 4, 2, C1) == GridPoint.tier("G3", 2**20)
    core = set(GRIDS["core"])
    assert GridPoint.tier("G3", 2**20, evals=(2**18, 2**19)) in core & set(GRIDS["budget"])
    assert GridPoint.tier("G3", 2**22, evals=(2**18, 2**19, 2**20, 2**21)) in core & set(GRIDS["budget4"])


def floor_law(P, D):
    return 1.5 + 400 * P ** -0.4 + 900 * D ** -0.35


def test_an_exact_law_has_no_spread_over_resamples_and_no_error_left_out():
    rows = rows_from(floor_law, [5e4, 1e5, 2e5, 4e5, 9e5], [2.6e5, 1e6, 4e6])
    samples = bootstrap_law(rows, n=20, seed=0)
    lo, hi = samples.interval(3e6, 4e7)
    assert lo == pytest.approx(floor_law(3e6, 4e7), abs=1e-4) and hi == pytest.approx(lo, abs=1e-4)
    assert np.allclose(samples.param("b"), 0.35, atol=1e-4)
    assert loo_error(rows) < 1e-5


def test_the_next_run_is_the_target_itself_when_it_is_a_candidate():
    sizes = [size_of(GridPoint.tier(t, 2**20)) for t in ("G1", "G2", "G3", "G4")]
    noise = np.random.default_rng(1).normal(0, 0.02, 12)
    rows = [dict(r, held_out=r["held_out"] + e) for r, e in zip(
        rows_from(floor_law, sizes, [2.6e5, 1e6, 4e6]), noise, strict=True)]
    target = GridPoint.tier("G5", 2**22)
    candidates = [GridPoint.tier("G1", 2**19), target]
    best, gains, var = next_run(rows, candidates, (size_of(target), target.tokens), n=60)
    assert best == target and 0 < gains[0] < gains[1] <= var
    assert size_of(target) == 934_656


def test_no_change_trains_the_points_own_bits_and_a_change_keeps_its_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    point = GridPoint.tier("G1", 8 * 1024)
    assert train_change(point, {})["digest"] == train_point(point)["digest"]
    tied = train_change(point, {"tie": True})
    assert tied["parameters"] == train_point(point)["parameters"] - 528 * 32
    table = effect_table({"tied": ({"tie": True}, lambda p: p)}, [point], {"G1": (1,)})
    assert table["tied"]["G1"] == [pytest.approx(tied["held_out"] - train_point(point)["held_out"])]


def test_a_recipe_keeps_its_counts_and_the_empty_recipe_reorders_the_same_tokens():
    import torch
    from lab.chat import load_tokenizer
    from lab.corpus import Corpus, Span
    train = torch.arange(10_000) % 500
    spans = [Span("math", "a", "train", 0, 6_000), Span("physics", "b", "train", 6_000, 10_000)]
    corpus = Corpus(load_tokenizer(), train, train[:2_000], spans)
    same, made = make_train(corpus, {})
    assert sorted(same.tolist()) == sorted(train.tolist()) and made["kept clean"] == 10_000
    small, made = make_train(corpus, {"unique": 2_500})
    assert len(small) == 2_500 and made["kept clean"] == 2_500
    dirty, made = make_train(corpus, {"junk": "random", "share": 0.5, "near": 0.2})
    assert made["kept junk"] + made["kept clean"] + made["kept near"] == len(dirty)
    assert made["kept junk"] >= 4 * 1024 and made["kept near"] >= 1024
    assert torch.equal(make_train(corpus, {"near": 0.2})[0], make_train(corpus, {"near": 0.2})[0])


def test_a_data_run_reports_its_junk_losses_and_its_data(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    r = train_data(GridPoint.tier("G1", 8 * 1024), {"unique": 2**15})
    assert set(r["junk_loss"]) == {"random", "salad", "spam"} and "junk random" not in r["by_domain"]
    assert r["data"]["kept clean"] == 2**15 and r["junk_loss"]["random"] > 5.5


def test_the_frontier_keeps_only_runs_no_cheaper_run_beats_and_an_exact_law_halves_each_gain():
    rows = [{"parameters": p, "tokens_seen": d, "held_out": loss} for p, d, loss in
            ((10, 100, 3.0), (10, 400, 3.1), (20, 400, 2.5), (40, 400, 2.6), (40, 800, 2.0))]
    assert [r["held_out"] for r in frontier(rows)] == [3.0, 2.5, 2.0] and budget_of(rows[0]) == 6000
    law = Law("hoffmann", {"E": 1.0, "A": 400.0, "a": 0.5, "B": 4000.0, "b": 0.5}, 0.0, 5)
    gains = marginal_value(LawSamples("hoffmann", [law, law]), [1e8, 16e8])
    assert gains[1]["gain"] == pytest.approx(gains[0]["gain"] / 2) and gains[0]["low"] == gains[0]["high"]


def test_a_projection_from_a_run_of_the_same_shape_is_exact_and_behaviour_keeps_the_bits(tmp_path, monkeypatch):
    reference = {"tokens_seen": 1000, "held_out": 2.0, "curve": {"250": 3.0, "500": 2.6}}
    assert project_final({"500": 3.6, "1000": 3.2}, 2000, reference) == pytest.approx(3.2 - 0.6)
    assert project_final(reference["curve"], 1000, reference) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        project_final({"1000": 3.2}, 2000, reference)
    point = GridPoint.tier("G1", 8 * 1024)
    r = train_behaviour(point)
    assert r["digest"] == train_point(point)["digest"] and "behaviour" not in r["by_domain"]
    assert 0 <= r["behaviour"]["next word"] <= 1 and 0 <= r["behaviour"]["repeats"] <= 1


def test_mup_is_the_labs_model_at_the_base_width_and_scales_hidden_rates_beyond_it():
    from lab.gpt import GPTConfig
    from lab.scaling import BASE, mup_model, train_width
    point = GridPoint(BASE, 4, 2, 8 * 1024)
    assert train_width(point, True)["digest"] == train_width(point, False)["digest"] == train_point(point)["digest"]
    model, mult = mup_model(GPTConfig(528, 4 * BASE, 4, 2, 64))
    assert len(mult) == 12 and set(mult.values()) == {0.25}
    assert abs(model.blocks[0].attention.query.weight.std().item() - 0.01) < 0.001


def test_a_prediction_is_written_once_refused_if_changed_and_scored_only_if_it_came_first(tmp_path):
    import time

    from lab.scaling import Prediction, interval_score, score
    path = tmp_path / "prediction.json"
    p = Prediction({"name": "G5"}, "held_out", 2.8, 2.7, 2.9, rivals={"line": 2.95})
    sha = p.write(path)
    assert len(sha) == 64 and Prediction.read(path) == p
    with pytest.raises(FileExistsError):
        p.write(path)
    s = score(Prediction.read(path), {"held_out": 2.75}, started=p.written + 1)
    assert s["inside"] and s["error"] == pytest.approx(0.05) and s["rivals"]["line"] == pytest.approx(0.2)
    assert s["score"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        score(p, {"held_out": 2.75}, started=p.written - 1)
    path.write_text(path.read_text().replace("2.8", "2.75"))
    with pytest.raises(ValueError):
        Prediction.read(path)
    assert interval_score(2.7, 2.9, 3.0) == pytest.approx(0.2 + 20 * 0.1) and time.time() > p.written
