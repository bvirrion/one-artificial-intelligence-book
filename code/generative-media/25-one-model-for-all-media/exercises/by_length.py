"""Exercise: the recogniser's word error rate and the cascade's count accuracy, by the number
of words in the sentence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import asr  # noqa: E402
from shared import accuracy, chapter_23, load, speech_test, transcripts  # noqa: E402

if __name__ == "__main__":
    truth, heard = transcripts()
    test = chapter_23().TEST
    model, tok, _ = load("cascade")
    for n in (2, 3, 4):
        idx = [i for i, u in enumerate(test) if len(u.words) == n]
        t, h = [truth[i] for i in idx], [heard[i] for i in idx]
        rows = [r for r in speech_test(tok, heard) if r[0] == "count"]
        acc = accuracy(model, tok, [rows[i] for i in idx])["count"]
        print(f"{n} words  {len(idx):3d} sentences  word error rate {100 * asr.wer(t, h):5.1f}%"
              f"  count right {acc:5.1f}%")
