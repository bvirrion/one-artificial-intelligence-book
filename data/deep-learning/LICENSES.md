# Data licences, Book 3

Only Fashion-MNIST is downloaded (approved by the user, 2026-11-05): `tools/fetch_data.py deep-learning` fetches it at run time into `.data-cache/deep-learning/` (gitignored), checked by sha256. `load_digits` comes with scikit-learn. Neither is stored in this repository. Any other dataset or weights download needs the user's manual approval first, probes included. Licences read at the source on 2026-11-05.

| File | Contents | Size | Licence and source |
|---|---|---|---|
| `fashion-*-ubyte.gz` (4 files) | Fashion-MNIST: 60,000 + 10,000 grey images of 28x28, 10 classes (Xiao, Rasul and Vollgraf, 2017) | 30 MB | MIT, Zalando SE: https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE. Notice below |

Bundled or generated:

| Source | Contents | Licence |
|---|---|---|
| `sklearn.datasets.load_digits` | 1,797 images of 8x8, a copy of the test set of UCI Optical Recognition of Handwritten Digits; the only image set the CI tests use | CC BY 4.0, https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits; scikit-learn is BSD-3-Clause |
| `lab/images.py` | Generated, seeded: spirals, grey shapes of 28x28, coloured textures of 32x32 | Ours |
| `lab/toylang.py` | A generated toy language | Ours |
| `data/language-models/one_course_sample.txt` | The series' corpus, ch. 18 at character level | See `data/language-models/LICENSES.md` |

Considered and not used:

- **CIFAR-10:** its page (https://www.cs.toronto.edu/~kriz/cifar.html) states no licence, so the licence rule cannot be met, and the host delivered about 90 kB/s and cut our download at 44 MB of 170 MB.
- **MNIST:** no licence statement we could read at a primary source. Fashion-MNIST has the same format with a clear licence.
- **MedMNIST** (CC BY 4.0, Zenodo record 10519652): a clean alternative, kept in reserve. Medical images add nothing to the teaching here.
- **EuroSAT:** fetched in Phase A, then deleted at the user's ruling. It stays out.
- **ResNet-18 ImageNet weights:** refused at the sync, deleted without being loaded.

## Printed samples

If the book prints sample images from Fashion-MNIST or the digits, it prints only a few, credits the source and licence next to the figure and in the book's credits or colophon, and says the images are not under the book's own licence.

## Notices

**Fashion-MNIST**, from https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/LICENSE, read 2026-11-05:

```
The MIT License (MIT)
Copyright © 2017 Zalando SE, https://tech.zalando.com

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

**The digits** (`sklearn.datasets.load_digits`): E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, 1998, https://doi.org/10.24432/C50P49. Licensed under Creative Commons Attribution 4.0 International: https://creativecommons.org/licenses/by/4.0/legalcode
