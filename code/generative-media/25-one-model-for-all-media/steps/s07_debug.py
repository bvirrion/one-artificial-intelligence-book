"""A wrong first word, from each system. The cascade's error can be read off its transcript;
the shared model's input is a string of unit numbers."""
from shared import AUDIO, answer, chapter_23, load, row, transcripts

if __name__ == "__main__":
    alm = chapter_23()
    truth, heard = transcripts()
    cascade, tok, _ = load("cascade")
    shared, _, _ = load("shared-50")
    units = alm.inputs("units", alm.TEST)
    q = "what is the first word?"
    for i, u in enumerate(alm.TEST):
        said = answer(cascade, tok, row(tok, 0, 0, f"{heard[i]} {q}"))
        if said != u.words[0][0]:
            print(f"sentence {i}: said {truth[i]!r}; transcript {heard[i]!r};"
                  f" cascade {said!r}")
            break
    for i, u in enumerate(alm.TEST):
        said = answer(shared, tok, row(tok, AUDIO, len(units[i]), q, None, "audio", units[i]))
        if said != u.words[0][0]:
            print(f"sentence {i}: said {truth[i]!r}; shared model {said!r}; its input:")
            print("   " + " ".join(str(int(k)) for k in units[i][:24]) + " ...")
            break
