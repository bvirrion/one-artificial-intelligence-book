"""The same counts for attention without its location term (content only), and for the run
trained without the guided-attention penalty."""

from lab import asr, tts
from s05_free_running import LENGTHS, free_run, sentences

if __name__ == "__main__":
    ctc = asr.asr("ctc")[0]
    print("model               words   never stopped   skip or repeat   recogniser WER")
    for name in ("attention", "content_only", "unguided"):
        model = tts.tts(name)[0]
        for n in LENGTHS:
            unstopped, faulty, wer = free_run(model, ctc, sentences(n))
            print(
                f"{name:<18}  {n:5d}   {unstopped:10d}/20   {faulty:11d}/20"
                f"   {100 * wer:13.1f}%"
            )
