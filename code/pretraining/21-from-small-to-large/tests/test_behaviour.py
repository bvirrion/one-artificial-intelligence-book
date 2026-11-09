"""What the chapter claims about its ladder, its changes and its shapes, without training: CI checks this."""
from lab.scaling import CHANGES, GRIDS, LADDER, size_of


def test_the_ladder_holds_about_ten_tokens_a_parameter_and_g4_is_the_core_grids_run():
    assert [p.name for p in LADDER] == ["G1", "G3", "G4"]
    assert all(9 < p.tokens / size_of(p) < 12.5 for p in LADDER)
    assert LADDER[-1] in GRIDS["core"]


def test_twice_the_heads_keeps_eight_dimensions_a_head_and_no_warmup_starts_at_the_peak():
    _, heads = CHANGES["twice the heads"]
    _, warm = CHANGES["no warmup"]
    for p in LADDER:
        q = heads(p)
        assert q.d // q.heads == 8 and size_of(q) == size_of(p)
        assert warm(p).config().lr(0) == p.config().peak and p.config().lr(0) < p.config().peak / 50


def test_each_shape_has_the_parameters_of_its_size_within_seven_per_cent():
    for q in GRIDS["shapes"]:
        base = next(p for p in LADDER if p.tokens == q.tokens)
        assert abs(size_of(q) / size_of(base) - 1) < 0.07 and q.blocks != base.blocks


def test_the_peaks_grid_reuses_the_ladders_own_runs_where_the_recipe_has_that_peak():
    for p in LADDER:
        runs = [q for q in GRIDS["peaks"] if q.name == p.name]
        assert len(runs) == 5 and (p in runs) == (p.config().peak in (2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2))
