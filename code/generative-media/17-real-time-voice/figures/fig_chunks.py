"""Chart data: streaming recognition, WER against the delay the chunking itself adds (half a
chunk plus the lookahead), for the chunk sizes and lookaheads of s04. No timings: the time
to read the last chunk is measured in s04 and is a few milliseconds."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import rt  # noqa: E402
from lab import asr  # noqa: E402
from s03_streaming_asr import TURNS, WAVES  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
texts = [text for _, text, _ in TURNS]
with open(OUT / "chunks.csv", "w", encoding="utf8") as f:
    f.write("chunk_ms,lookahead_ms,delay_ms,wer\n")
    for chunk, right in ((8, 0), (16, 0), (32, 0), (64, 0), (16, 16), (16, 32), (16, 64)):
        wer = 100 * asr.wer(texts, [rt.recognise(w, chunk, right=right) for w in WAVES])
        f.write(f"{10 * chunk},{10 * right},{5 * chunk + 10 * right},{wer:.1f}\n")
