"""What the chapter claims about its recipes and its filter, without training: CI checks this."""
import pytest
from lab.corpus import load_corpus
from lab.scaling import PIECE, make_train


@pytest.fixture(scope="module")
def corpus():
    return load_corpus("base")


def test_a_smaller_corpus_holds_exactly_its_unique_tokens_and_junk_keeps_the_size(corpus):
    for unique in (2**15, 2**17, 2**20):
        train, made = make_train(corpus, {"unique": unique})
        assert len(train) == unique == made["kept clean"]
    train, made = make_train(corpus, {"junk": "salad", "share": 0.3})
    assert len(train) == len(corpus.train) == made["kept clean"] + made["kept junk"]
    assert 0.29 < made["kept junk"] / len(train) < 0.31


def test_the_filter_catches_random_tokens_and_spam_and_lets_most_word_salad_through(corpus):
    made = {kind: make_train(corpus, {"junk": kind, "share": 0.3, "filter": True})[1] for kind in ("random", "salad",
                                                                                                    "spam")}
    caught = {k: m["removed junk"] / (m["removed junk"] + m["kept junk"]) for k, m in made.items()}
    assert caught["random"] == 1.0 and caught["spam"] > 0.99 and caught["salad"] < 0.1
    lost = made["random"]["removed clean"] / (made["random"]["removed clean"] + made["random"]["kept clean"])
    assert lost < 0.02


def test_a_recipe_is_the_same_corpus_every_time_and_near_copies_take_their_share(corpus):
    recipe = {"unique": 64 * PIECE, "near": 0.5}
    train, made = make_train(corpus, recipe)
    assert (train == make_train(corpus, recipe)[0]).all()
    assert 0.4 < made["kept near"] / len(train) < 0.6
