"""A new file: tests on data, not code. Shards of the sample corpus are written with lab.shards; three tests run on
them, then on three planted defects: a flipped byte, a reader with the wrong integer type, and an empty document."""
import tempfile

import numpy as np
from kit import tok
from lab.data import DATA
from lab.shards import DTYPE, write_shards

texts = (DATA / "one_course_sample.txt").read_text(encoding="utf8").split("\n\n")


def test_checksums(manifest, dtype, docs):
    assert manifest.verify() == [], f"changed since written: {manifest.verify()}"


def test_token_range(manifest, dtype, docs):
    for s in manifest.shards:
        ids = np.frombuffer((manifest.root / s.file).read_bytes(), dtype=dtype)
        assert len(ids) == s.tokens and ids.max() < tok.vocab_size, f"{s.file}: {len(ids)} ids, largest {ids.max()}"


def test_no_empty_document(manifest, dtype, docs):
    empty = [i for i, (_, _, text) in enumerate(docs) if not text.strip()]
    assert not empty, f"empty documents at {empty}"


def grade(label, docs, dtype=DTYPE, flip=False):
    with tempfile.TemporaryDirectory() as root:
        manifest = write_shards(docs, root, 20_000, tok)
        if flip:
            path = manifest.root / manifest.shards[1].file
            data = bytearray(path.read_bytes())
            data[1000] ^= 1
            path.write_bytes(bytes(data))
        failed = []
        for test in (test_checksums, test_token_range, test_no_empty_document):
            try:
                test(manifest, dtype, docs)
            except AssertionError as error:
                failed.append(f"{test.__name__} ({error})")
    print(f"{label:22s} {len(manifest.shards)} shards; {'; '.join(failed) or 'all pass'}")


docs = [("sample", i, text) for i, text in enumerate(texts) if text.strip()]
grade("clean", docs)
grade("one byte flipped", docs, flip=True)
grade("read as uint8", docs, dtype=np.uint8)
grade("an empty document", docs[:40] + [("sample", 40, "  ")] + docs[40:])
