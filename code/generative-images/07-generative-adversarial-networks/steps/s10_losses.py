from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from s08_dcgan import trained

if __name__ == "__main__":
    _, snaps, log = trained()
    reader, test = fashion_classifier(), load_fashion()[2][:500]
    reference = reader.embed(test)
    print("step  D loss  G loss   reader sure  Frechet (500 samples)")
    for (step, dl, gl), samples in zip(log, snaps, strict=True):
        sure = (reader.probs(samples).max(1).values >= 0.9).float().mean()
        frechet = fid_from_features(reference, reader.embed(samples))
        print(f"{step:4d} {dl:7.3f} {gl:7.3f} {sure:13.3f} {frechet:9.2f}")
    real = (reader.probs(test).max(1).values >= 0.9).float().mean()
    other = fid_from_features(reference, reader.embed(load_fashion()[2][500:1000]))
    print(f"real test images: reader sure {real:.3f}, Frechet {other:.2f}")
