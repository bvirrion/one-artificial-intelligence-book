from s02_simsiam import encoder, networks
from s04_train import trained as chapter_24
from s05_probe import probe
from s08_mae import MAE, trained_mae
from torch import nn

if __name__ == "__main__":
    labels = {"trainer": "s07_supervised:supervised", "labelled": True, "n": 1_000,
              "data_seed": 1}
    rows = [("pixels", nn.Flatten(), None), ("convolutional, untrained", encoder(), None),
            ("contrastive (chapter 24)", *chapter_24()[::2]),
            ("supervised, 1,000 labels", *chapter_24(**labels)[::2])]
    byol = {"trainer": "s05_momentum:byol", "tau": 0.99}
    for name, changes in (("SimSiam", {}), ("BYOL, tau 0.99", byol),
                          ("VICReg", {"trainer": "s07_vicreg:vicreg"})):
        rows.append((name, *networks(**changes)[::2]))
    rows += [("transformer, untrained", MAE(), None), ("MAE, 75% hidden", *trained_mae())]
    print("encoder                    probe   training seconds")
    for name, f, record in rows:
        seconds = f"{record['seconds']:16.0f}" if record else f"{'-':>16s}"
        print(f"{name:25s}  {probe(f):.3f}   {seconds}")
