"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import math
from pathlib import Path

import numpy as np
import pytest
from lab.retrieval import ExactIndex, HNSWIndex, IVFIndex, LSHIndex, embed_paragraphs, normalise, recall_at_k

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    centres = normalise(rng.standard_normal((20, 32), dtype=np.float32))
    x = normalise(centres[rng.integers(20, size=2000)] + 0.3 * rng.standard_normal((2000, 32), dtype=np.float32))
    q = normalise(centres[rng.integers(20, size=100)] + 0.3 * rng.standard_normal((100, 32), dtype=np.float32))
    return x, q, ExactIndex().build(x).search(q, 10)


def test_exact_returns_the_largest_dot_products_in_order(data):
    x, q, truth = data
    scores = q @ x.T
    assert np.array_equal(truth, np.argsort(-scores, axis=1)[:, :10])


def test_recall_at_k_counts_the_overlap():
    assert recall_at_k(np.array([[1, 2], [3, 4]]), np.array([[2, 9], [9, 8]])) == 0.25
    assert recall_at_k(np.array([[1, 2], [3, 4]]), np.array([2, 7])) == 0.5


def test_recall_rejects_wrong_lengths():
    with pytest.raises(ValueError):
        recall_at_k(np.array([[1, 2]]), np.array([[1], [2]]))


def test_ivf_recall_rises_with_nprobe_and_reaches_one(data):
    x, q, truth = data
    ivf = IVFIndex(45).build(x)
    scores = []
    for nprobe in (1, 4, 45):
        ivf.nprobe = nprobe
        scores.append(recall_at_k(ivf.search(q, 10), truth))
    assert scores[0] < scores[1] < scores[2] and scores[2] == 1.0


def test_lsh_collisions_follow_the_angle():
    rng = np.random.default_rng(1)
    planes = rng.standard_normal((4000, 16))
    u, v = normalise(rng.standard_normal((2, 16)))
    agree = (((u @ planes.T) > 0) == ((v @ planes.T) > 0)).mean()
    assert abs(agree - (1 - math.acos(u @ v) / math.pi)) < 0.03


def test_more_tables_find_more(data):
    x, q, truth = data
    one = recall_at_k(LSHIndex(10, 1).build(x).search(q, 10), truth)
    many = recall_at_k(LSHIndex(10, 8).build(x).search(q, 10), truth)
    assert many > one


def test_hnsw_finds_neighbours_and_ef_helps(data):
    x, q, truth = data
    index = HNSWIndex(M=8, ef_construction=40).build(x)
    index.ef_search = 5
    low = recall_at_k(index.search(q, 10), truth)
    index.ef_search = 80
    high = recall_at_k(index.search(q, 10), truth)
    assert high > low and high > 0.95


def test_hnsw_layers_shrink_as_one_over_m(data):
    x, _, _ = data
    index = HNSWIndex(M=8, ef_construction=16).build(x)
    assert 0.08 < len(index.links[1]) / len(x) < 0.17


def test_hnsw_links_are_capped(data):
    x, _, _ = data
    index = HNSWIndex(M=4, ef_construction=16).build(x)
    assert max(len(v) for v in index.links[0].values()) <= 8


def test_a_search_without_a_visited_set_never_ends():
    ns: dict = {}
    src = (STEPS / "s10_no_visited.py").read_text()
    exec(src.split('print("with a visited')[0], ns)  # noqa: S102
    assert ns["walk"](1000, True)[0] == 4 and ns["walk"](1000, False)[0] == 1000


def test_embedding_is_unit_length_and_weights_matter():
    vectors = {"vocab": ["cell", "the"], "word": np.array([[1.0, 0.0], [0.0, 1.0]]), "freq": np.array([1.0, 99.0])}
    plain = embed_paragraphs(["the cell"], vectors)
    weighted = embed_paragraphs(["the cell"], vectors, a=1e-2)
    assert abs(np.linalg.norm(plain) - 1) < 1e-6 and abs(np.linalg.norm(weighted) - 1) < 1e-6
    assert weighted[0, 0] > plain[0, 0]
    assert embed_paragraphs(["zzz"], vectors).sum() == 0


def test_query_from_the_index_is_its_own_neighbour(data):
    x, q, _ = data
    ivf = IVFIndex(45, nprobe=1).build(x)
    inside = recall_at_k(ivf.search(x[:100], 1), ExactIndex().build(x).search(x[:100], 1))
    fresh = recall_at_k(ivf.search(q, 1), ExactIndex().build(x).search(q, 1))
    assert inside > 0.95 and inside > fresh


def test_cut_of_a_raw_sum_favours_length():
    x = np.array([[1.0, 0.0], [5.0, 5.0]], dtype=np.float32)
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    assert ExactIndex().build(x).search(q, 1)[0, 0] == 1
    assert ExactIndex().build(normalise(x)).search(q, 1)[0, 0] == 0
