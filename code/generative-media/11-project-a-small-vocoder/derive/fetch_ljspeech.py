"""LJ Speech 1.1 (public domain; approved by the user on 2026-11-14 for chapters 11 and 19, at most
one hour used). Streams the archive once from data.keithito.com, never stores it, and keeps only a
derived cache in .data-cache/generative-media/: the first clips of the archive, in archive order,
up to one hour, resampled from 22,050 to 16,000 Hz and stored as float16, with their normalized
transcriptions. Run by hand: python derive/fetch_ljspeech.py. No test needs its output."""
import csv
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))
from lab import audio  # noqa: E402

URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
CACHE = ROOT / ".data-cache" / "generative-media"
OUT = CACHE / "ljspeech_1h_16k.npz"
LIMIT = 3600.0  # seconds of audio kept, at most


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "book-tools/1.0"})
    ids, waves, total, texts, start = [], [], 0.0, None, time.time()
    with urllib.request.urlopen(request, timeout=120) as response, \
            tarfile.open(fileobj=response, mode="r|bz2") as archive:
        for member in archive:
            name = member.name.rsplit("/", 1)[-1]
            if name == "metadata.csv":
                rows = csv.reader(io.StringIO(archive.extractfile(member).read().decode("utf8")),
                                  delimiter="|", quoting=csv.QUOTE_NONE)
                texts = {row[0]: row[2] for row in rows}
            elif name.endswith(".wav") and total < LIMIT:
                sr, data = wavfile.read(io.BytesIO(archive.extractfile(member).read()))
                x = audio.resample(data.astype(np.float64) / 32768, sr, audio.SR)
                if total + len(x) / audio.SR > LIMIT:  # never more than the hour
                    total = LIMIT
                    continue
                ids.append(name[:-4])
                waves.append(x.astype(np.float16))
                total += len(x) / audio.SR
            if total >= LIMIT and texts is not None:
                break
    if texts is None:
        raise SystemExit("metadata.csv not found in the archive")
    lengths = np.array([len(w) for w in waves])
    np.savez(OUT, ids=np.array(ids), lengths=lengths, audio=np.concatenate(waves),
             text=np.array([texts[i] for i in ids]))
    print(f"kept {len(ids)} clips, {lengths.sum() / audio.SR / 60:.1f} min at {audio.SR} Hz, "
          f"in {(time.time() - start) / 60:.1f} min; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
