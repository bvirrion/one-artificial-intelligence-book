"""The cascade: chapter 12's recogniser writes each of chapter 23's 300 test sentences down,
and a text model, the assistant with adapters trained on true transcripts, answers chapter
23's three questions from the transcript. Word error rate, and accuracy on true and on
recognised transcripts."""
from lab import asr
from shared import accuracy, load, show, speech_test, transcripts

if __name__ == "__main__":
    truth, heard = transcripts()
    print(f"word error rate {100 * asr.wer(truth, heard):.1f}%")
    for t, h in list(zip(truth, heard, strict=True))[:3]:
        print(f"   said {t!r:<26} heard {h!r}")
    model, tok, run = load("cascade")
    print(f"text model trained in {run['seconds'] / 60:.1f} min")
    show("true text", accuracy(model, tok, speech_test(tok, truth)))
    show("recognised", accuracy(model, tok, speech_test(tok, heard)))
