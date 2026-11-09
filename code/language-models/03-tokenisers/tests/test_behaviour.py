"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import hashlib
import json
import random
from pathlib import Path

import pytest
from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer, _merge, train

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def run_until(path, stop=None, edits=()):
    src = path.read_text(encoding="utf8")
    for old, new in edits:
        assert old in src
        src = src.replace(old, new)
    ns: dict = {}
    exec(src if stop is None else src.split(stop)[0], ns)  # noqa: S102
    return ns


@pytest.fixture(scope="module")
def hand():
    return run_until(STEPS / "s06_decode.py", 'for s in ("The light')


def test_merge_replaces_every_occurrence_without_overlap(hand):
    assert hand["merge"]([1, 2, 1, 2, 3], (1, 2), 9) == [9, 9, 3]
    assert hand["merge"]([1, 1, 1], (1, 1), 9) == [9, 1]


def test_the_step_merge_is_the_labs():
    ns = run_until(STEPS / "s03_merge.py", "pair = max(counts")
    rng = random.Random(0)
    ids = [rng.randrange(4) for _ in range(300)]
    assert ns["merge"](ids, (1, 2), 9) == _merge(ids, (1, 2), 9)


def test_a_merge_that_overlaps_is_rejected():
    def broken(ids, pair, new):
        out = []
        for i, x in enumerate(ids):
            out.append(new if i + 1 < len(ids) and (x, ids[i + 1]) == pair else x)
        return out

    assert broken([1, 2, 3], (1, 2), 9) != _merge([1, 2, 3], (1, 2), 9)


def test_each_count_is_the_saving(hand):
    assert len(hand["current"]) == 18


def test_encoding_replays_training(hand):
    text = "The light of the star, the light of the sun."
    assert hand["encode"](text) == hand["current"]


@pytest.mark.parametrize("order", ["rank", "reversed"])
def test_round_trip_holds_in_any_order(order):
    tok = Tokenizer.load(DATA / "merges_512.json")
    table = sorted(tok.merges, key=tok.merges.get, reverse=order == "reversed")
    text = "The cell's 2 forms (see above)\n\nmeet caf\u00e9 at 3.14!"
    ids = list(text.encode("utf8"))
    for pair in table:
        ids = _merge(ids, pair, tok.merges[pair])
    assert tok.decode(ids) == text


def test_pieces_cover_the_text():
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:50_000]
    assert "".join(PIECE.findall(text)) == text
    assert "".join(PIECE.findall(" a\t\n\nb  c.\n")) == " a\t\n\nb  c.\n"


def test_no_merge_crosses_a_word():
    merges = train((DATA / "one_course_sample.txt").read_text(encoding="utf8")[:20_000], 300)
    vocab = Tokenizer(merges).vocab
    assert not [t for i, t in vocab.items() if i >= 256 and b" " in t[1:]]


def test_our_training_is_the_labs():
    ns = run_until(STEPS / "s10_same_as_lab.py", "text = (DATA")
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:20_000]
    assert ns["our_train"](text, 300) == train(text, 300)


def test_a_different_tie_rule_changes_the_table():
    ns = run_until(STEPS / "s10_same_as_lab.py", "text = (DATA", [("key=lambda p: (-counts[p], p)", "key=lambda p: (-counts[p], -p[0], -p[1])")])
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:20_000]
    assert ns["our_train"](text, 300) != train(text, 300)


def test_a_token_can_end_inside_a_character():
    tok = Tokenizer([(99, 97), (256, 102)])
    ids = tok.encode("caf\u00e9")
    assert ids == [257, 195, 169] and tok.decode(ids) == "caf\u00e9"
    assert "".join(tok.token_text(i) for i in ids) != "caf\u00e9"
    with pytest.raises(UnicodeDecodeError):
        tok.vocab[195].decode("utf8")


def test_the_order_bug_passes_the_round_trip():
    ns = run_until(STEPS / "s13_wrong_order.py", "pieces = PIECE")
    text = "the temperature of the energy"
    wrong = [i for p in PIECE.findall(text) for i in ns["leftmost_first"](p)]
    right = [i for p in PIECE.findall(text) for i in ns["by_rank"](p)]
    assert ns["tok"].decode(wrong) == text and wrong != right


def test_the_digest_tells_the_tables_apart():
    a = [tuple(p) for p in json.loads((DATA / "merges_512.json").read_text())]
    b = train((DATA / "one_course_sample.txt").read_text(encoding="utf8")[100_000:150_000], 300)

    def digest(m):
        return hashlib.sha256(json.dumps(m).encode()).hexdigest()[:12]

    assert digest(a) == "967b1741180d" and digest(a) != digest(b)


def test_tidying_whitespace_fails_only_on_some_inputs():
    tok = Tokenizer.load(DATA / "merges_512.json")

    def tidy(s):
        return " ".join(s.split())

    assert tok.decode(tok.encode(tidy("one two three"))) == "one two three"
    assert tok.decode(tok.encode(tidy("one\n\ntwo"))) != "one\n\ntwo"


def test_incremental_training_gives_the_same_merges():
    ns = run_until(HERE / "exercises/fast_train.py", "text = (DATA")
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:30_000]
    assert ns["fast_train"](text, 320) == train(text, 320)


def test_the_minimum_is_a_lower_bound():
    ns = run_until(HERE / "exercises/longest_match.py", "METHODS = ")
    tok = ns["tok"]
    for piece in PIECE.findall(ns["held"][:4000]):
        best = ns["fewest"](piece)
        assert b"".join(tok.vocab[i] for i in best) == piece.encode()
        assert len(best) <= min(len(tok._encode_piece(piece)), len(ns["longest_match"](piece)))
