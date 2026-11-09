"""The acceptance test of the chapter, and what its prose claims, run from the steps, with mutants the checks catch."""
import contextlib
import importlib.util
import io
import itertools
import sys
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def mutant(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


GRAMMAR = load("s01_grammar")
BASE = load("s02_baseline")
VIT = load("s04_viterbi")
RAW = load("s05_raw")
SUF = load("s06_suffixes")
EM = load("s07_unsupervised")
HMM = VIT.HMM(BASE.TRAIN)


def words(sents):
    return [[w for w, _ in s] for s in sents]


def brute_force(model, ws):
    """The best path by scoring all K^T tag sequences at once."""
    e, K = model.emissions(ws), len(model.tags)
    paths = np.array(list(itertools.product(range(K), repeat=len(ws))))
    score = model.log_trans[-1][paths[:, 0]] + e[np.arange(len(ws)), paths].sum(1)
    score += model.log_trans[paths[:, :-1], paths[:, 1:]].sum(1)
    return [model.tags[i] for i in paths[score.argmax()]]


SHORT = [ws for ws in words(BASE.DEV) if len(ws) <= 5]


def test_acceptance_hmm_beats_the_baseline_on_test():
    base = BASE.accuracy([BASE.MostFrequentTag(BASE.TRAIN).tag(ws) for ws in words(BASE.TEST)], BASE.TEST)
    hmm = BASE.accuracy([HMM.tag(ws) for ws in words(BASE.TEST)], BASE.TEST)
    assert hmm > base + 0.04


def test_acceptance_viterbi_matches_brute_force():
    assert len(SHORT) > 150
    for ws in SHORT:
        assert HMM.tag(ws) == brute_force(HMM, ws)


def test_mutant_viterbi_with_wrong_back_pointers_is_caught():
    space = mutant("s04_viterbi", "back.append(cand.argmax(0))", "back.append(cand.argmax(1))")
    model = space["HMM"](BASE.TRAIN)
    assert any(model.tag(ws) != brute_force(model, ws) for ws in SHORT)


def test_acceptance_flat_transitions_equal_the_emission_only_tagger():
    flat = VIT.HMM(BASE.TRAIN)
    flat.log_trans = np.full_like(flat.log_trans, -np.log(len(flat.tags)))
    for ws in words(BASE.DEV[:300]):
        assert flat.tag(ws) == [flat.tags[i] for i in flat.emissions(ws).argmax(1)]
    real = [HMM.tag(ws) for ws in words(BASE.DEV[:300])]  # the real transitions make another tagger
    assert real != [flat.tag(ws) for ws in words(BASE.DEV[:300])]


def test_smoothed_tables_are_distributions_and_unseen_mass_favours_closed_classes():
    assert np.allclose(np.exp(HMM.log_trans).sum(1), 1) and np.allclose(np.exp(HMM.log_emit).sum(1), 1)
    unseen = np.exp(HMM.log_emit[:, -1])
    assert HMM.tags[int(unseen.argmax())] == "SCONJ" and HMM.tags[int(unseen.argmin())] == "NOUN"


def test_raw_probabilities_underflow_and_fall_to_tag_zero():
    para = sum(BASE.DEV[:50], [])
    ws = [w for w, _ in para]
    raw, logs = RAW.RawHMM(BASE.TRAIN), HMM
    tagged, good = raw.tag(ws), logs.tag(ws)
    assert raw.final == 0.0
    assert set(tagged[-50:]) == {raw.tags[0]} == {"ADJ"}
    assert tagged[:50] == good[:50]
    assert raw.tag(words(BASE.DEV[:1])[0]) == logs.tag(words(BASE.DEV[:1])[0])


def test_suffixes_help_unseen_words_and_mutant_from_frequent_words_is_caught():
    def unseen_accuracy(model):
        tagged = [model.tag(ws) for ws in words(BASE.DEV)]
        return BASE.accuracy(tagged, BASE.DEV, lambda w: w not in model.w_ix)
    assert unseen_accuracy(SUF.SuffixHMM(BASE.TRAIN)) > 0.95 > unseen_accuracy(HMM) + 0.15
    space = mutant("s06_suffixes", "if freq[w] <= rare:", "if freq[w] > rare:")
    assert unseen_accuracy(space["SuffixHMM"](BASE.TRAIN)) < 0.95


def test_e_step_counts_are_complete_and_mutant_without_scaling_is_caught():
    sents = BASE.TRAIN[:200]
    vocab = {w: i for i, w in enumerate(sorted({w for s in sents for w, _ in s}))}
    xs = [np.array([vocab[w] for w, _ in s]) for s in sents]
    rng = np.random.default_rng(1)
    start, A, B = np.full(4, 0.25), rng.dirichlet(np.ones(4), 4), rng.dirichlet(np.ones(len(vocab)), 4)
    n_start, n_trans, n_emit, _, _ = EM.e_step(xs, start, A, B)
    tokens = sum(map(len, xs))
    assert np.isclose(n_start.sum(), len(xs)) and np.isclose(n_emit.sum(), tokens)
    assert np.isclose(n_trans.sum(), tokens - len(xs))
    history = []
    for _ in range(8):
        n_start, n_trans, n_emit, ll, _ = EM.e_step(xs, start, A, B)
        history.append(ll)
        start, A, B = n_start / n_start.sum(), n_trans / n_trans.sum(1, keepdims=True), n_emit / n_emit.sum(1, keepdims=True)
    assert all(b >= a - 1e-6 for a, b in zip(history, history[1:], strict=False))
    bad = mutant("s07_unsupervised", "beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]",
                 "beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1])")
    assert not np.isclose(bad["e_step"](xs, start, A, B)[2].sum(), tokens)


def test_many_to_one_by_hand():
    score, names = EM.many_to_one([0, 0, 1, 1, 2], ["A", "A", "A", "B", "B"])
    assert names == {0: "A", 1: "A", 2: "B"} and np.isclose(score, 0.8)


def test_grammar_places_adverbs_last_and_noise_moves_them():
    clean, noisy = GRAMMAR.generate(1500, noise=0.0), GRAMMAR.generate(1500)
    after = lambda corpus, tag: {s[i + 1][1] for s in corpus for i in range(len(s) - 1) if s[i][1] == tag}  # noqa: E731
    before = lambda corpus, tag: {s[i - 1][1] for s in corpus for i in range(1, len(s)) if s[i][1] == tag}  # noqa: E731
    assert after(clean, "ADV") <= {"CONJ", "PUNCT"}
    assert not before(clean, "VERB") & {"DET", "ADJ", "NUM"}
    assert after(noisy, "ADV") & {"DET", "NUM", "PRON"}
    assert noisy == BASE.CORPUS[:1500]


def test_batched_window_tagging_equals_one_sentence_at_a_time():
    disc_mod = load("s08_discriminative")
    curves = load("s10_curves")
    disc = disc_mod.Discriminative(BASE.TRAIN[:200])
    dev = BASE.DEV[:60]
    assert [list(t) for t in curves.tag_all(disc, dev)] == [disc.tag(ws) for ws in words(dev)]
