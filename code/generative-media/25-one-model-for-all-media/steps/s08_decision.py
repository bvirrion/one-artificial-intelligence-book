"""A decision table from the chapter's cached runs: for each system, its mean accuracy on the
speech questions and on the image questions, its training minutes on this laptop, and whether
its errors can be read."""
from shared import accuracy, image_test, load, speech_test, transcripts

if __name__ == "__main__":
    heard = transcripts()[1]
    cascade, tok, c = load("cascade")
    image, _, i = load("image")
    audio, _, a = load("audio")
    shared, _, s = load("shared-50")
    units, images = speech_test(tok), image_test(tok)
    on_images = accuracy(image, tok, images)["mean"]
    rows = [("cascade + image model", accuracy(cascade, tok, speech_test(tok, heard))["mean"],
             on_images, c["seconds"] + i["seconds"], "the transcript"),
            ("two specialists", accuracy(audio, tok, units)["mean"], on_images,
             a["seconds"] + i["seconds"], "no"),
            ("one shared model", accuracy(shared, tok, units)["mean"],
             accuracy(shared, tok, images)["mean"], s["seconds"], "no")]
    print(f"{'system':<22} {'speech':>7} {'images':>7} {'train min':>10}  readable")
    for name, sp, im, seconds, readable in rows:
        print(f"{name:<22} {sp:7.1f} {im:7.1f} {seconds / 60:10.1f}  {readable}")
