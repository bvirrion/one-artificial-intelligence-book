"""Every number printed in the answers to Book 20, chapter 26 (Vision and Audio): IoU under scaling, greedy
non-maximum suppression, average precision with duplicates, zero-shot probabilities and prompt averages, ViT token
counts and position tables, anchors that miss an object, aliasing, STFT frames and bins, mel filter widths,
quantisation noise, spectrogram sizes, the contrastive floor of duplicate captions, and four frequency estimates."""

import math

import numpy as np

NONNUMERIC = {}
FS, NFFT, HOP = 16_000, 512, 160


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area - inter)


def test_q1():
    assert round(iou((-6, -6, 6, -6 + 12), (-5, -5, 5, 5)), 3) == 0.694
    assert round(1 / 1.44, 3) == 0.694 and round(math.sqrt(2), 3) == 1.414 and round(1 / math.sqrt(0.75), 3) == 1.155
    assert round(iou((2, 2, 8, 8), (0, 0, 10, 10)), 2) == 0.36
    assert round(iou((-5 / 1.2, -5 / 1.2, 5 / 1.2, 5 / 1.2), (-5, -5, 5, 5)), 3) == 0.694


def test_q2():
    tokens = [(224 // 16) ** 2 + 1, (224 // 8) ** 2 + 1, (384 // 16) ** 2 + 1]
    assert tokens == [197, 785, 577]
    assert round((784 / 196) ** 2) == 16 and round((576 / 196) ** 2, 1) == 8.6
    assert round((785 / 197) ** 2, 1) == 15.9 and round((577 / 197) ** 2, 1) == 8.6
    assert round(785 / 197) == 4 and round(577 / 197, 1) == 2.9


def alias(f, fs):
    f = f % fs
    return min(f, fs - f)


def test_q3():
    assert [alias(f, 16) for f in (6, 9, 13)] == [6, 7, 3] and alias(6, 10) == 4 and alias(10, 48 / 3) == 6
    t = np.arange(4800) / 48_000
    x = np.sin(2 * np.pi * 10_000 * t)[::3]
    spec = np.abs(np.fft.rfft(x))
    assert np.argmax(spec) * 16_000 / len(x) == 6000


def test_q4():
    def peaks(n, phase, nfft=8192):
        x = np.arange(n) / FS
        sig = np.sin(2 * np.pi * 1000 * x) + np.sin(2 * np.pi * 1020 * x + phase)
        mag = np.abs(np.fft.rfft(sig * np.hanning(n), nfft))
        f = np.fft.rfftfreq(nfft, 1 / FS)
        s = mag[(f > 960) & (f < 1060)]
        return sum(1 for i in range(1, len(s) - 1) if s[i] > s[i - 1] and s[i] > s[i + 1] and s[i] > 0.5 * s.max())

    phases = np.linspace(0, 2 * np.pi, 9)[:-1]
    assert round(2 / 20 * FS) == 1600 and round(2 / 0.025) == 80 and round(FS / 8192, 2) == 1.95
    assert [peaks(1600, p) for p in phases] == [2] * 8
    assert sum(peaks(400, p) == 1 for p in phases) == 7


def nms(boxes, scores, thr):
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= thr for j in keep):
            keep.append(i)
    return sorted(keep)


def test_q5():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (20, 0, 30, 10), (5, 0, 15, 10), (21, 1, 31, 11)]
    scores = [0.9, 0.8, 0.75, 0.7, 0.6]
    a, b, c, d, e = boxes
    assert [round(iou(*p), 3) for p in ((a, b), (c, e), (a, d), (b, d))] == [0.681, 0.681, 0.333, 0.37]
    assert iou(a, b) == 81 / 119 and iou(a, d) == 50 / 150
    names = "ABCDE"
    assert ["".join(names[i] for i in nms(boxes, scores, t)) for t in (0.5, 0.3, 0.7)] == ["ACD", "AC", "ABCDE"]


def average_precision(labels, n_pos):
    tp = np.cumsum(labels)
    prec = tp / np.arange(1, len(labels) + 1)
    return float(sum(prec[i] for i, v in enumerate(labels) if v) / n_pos)


def test_q6():
    ranked = [1] * 10 + [0] * 10
    assert average_precision(ranked, 10) == 1.0 and sum(ranked) / len(ranked) == 0.5
    # one object's duplicate (0.85) outranks another object's best box (0.8)
    worse = [1] * 9 + [0, 1] + [0] * 9
    assert average_precision(worse, 10) < 1.0


def test_q7():
    logits = 100 * np.array([0.31, 0.28, 0.22])
    p = np.exp(logits - logits.max())
    p /= p.sum()
    assert [round(v, 3) for v in p[:2]] == [0.952, 0.047] and round(p[2], 4) == 0.0001
    assert round(math.exp(3)) == 20
    norm = math.sqrt(0.25 * (1 + 1 + 2 * 0.8))
    assert round(norm**2, 3) == 0.9 and round(norm, 3) == 0.949 and round(0.29 / norm, 3) == 0.306
    # a concrete construction: unit image u and two unit prompts with the given cosines
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    u, e1, e2 = q.T
    ta = 0.31 * u + math.sqrt(1 - 0.31**2) * e1
    c = (0.8 - 0.31 * 0.27) / math.sqrt(1 - 0.31**2)
    tb = 0.27 * u + c * e1 + math.sqrt(1 - 0.27**2 - c**2) * e2
    assert abs(ta @ tb - 0.8) < 1e-12
    avg = (ta + tb) / np.linalg.norm(ta + tb)
    assert round(float(avg @ u), 3) == 0.306


def mel(f):
    return 2595 * np.log10(1 + f / 700)


def hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def test_q8():
    assert round(mel(1000)) == 1000 and round(mel(8000)) == 2840 and round(math.log10(1 + 1000 / 700), 4) == 0.3854
    pts = hz(np.linspace(0, mel(8000), 82))
    spacing = mel(8000) / 81
    assert round(spacing, 2) == 35.06
    assert round(pts[2] - pts[0]) == 45 and round(pts[1] - pts[0]) == 22 and round(pts[-1] - pts[-3]) == 525
    assert round(2595 / (700 * math.log(10)), 2) == 1.61 and round(2595 / (8700 * math.log(10)), 3) == 0.130
    assert pts[1] - pts[0] < FS / NFFT


def test_q9():
    assert round(6.02 * 16 + 1.76, 1) == 98.1 and round(10 * math.log10(1.5), 2) == 1.76
    assert round(20 * math.log10(2), 2) == 6.02
    assert round(6.02 * 16 + 1.76 - 30, 1) == 68.1 and round((68.1 - 1.76) / 6.02, 1) == 11.0
    assert round(30 / 6.02) == 5
    rng = np.random.default_rng(0)
    t = np.arange(200_000)
    x = np.sin(2 * np.pi * t / 97.3 + 0.4)
    step = 2 / 2**16
    err = np.round(x / step) * step - x
    snr = 10 * math.log10(0.5 / err.var())
    assert abs(snr - 98.1) < 0.3 and rng is not None


def test_q10():
    assert 2 * (NFFT // 2 + 1) == 514 and round(514 / 160, 2) == 3.21 and 514 * 100 == 51_400
    assert 80 * 100 == 8000 and 8000 / FS == 0.5 and 16 * FS == 256_000
    rng = np.random.default_rng(0)
    x = rng.normal(size=FS // 4)
    w = np.hanning(NFFT + 1)[:-1]
    starts = range(0, len(x) - NFFT + 1, HOP)
    y, wsum = np.zeros_like(x), np.zeros_like(x)
    for s in starts:
        frame = np.fft.irfft(np.fft.rfft(x[s : s + NFFT] * w), NFFT)
        y[s : s + NFFT] += frame * w
        wsum[s : s + NFFT] += w**2
    inner = slice(NFFT, len(x) - NFFT)
    assert np.allclose(y[inner] / wsum[inner], x[inner])


def test_q11():
    assert round(iou((0, 0, 32, 32), (8, 8, 40, 40)), 3) == 0.391 and 576 / 1472 == iou((0, 0, 32, 32), (8, 8, 40, 40))
    assert iou((0, 0, 32, 32), (8, 0, 40, 32)) == 0.6
    d = 32 - math.sqrt(2 / 3 * 1024)
    assert round(d, 2) == 5.87 and round(2 * d, 1) == 11.7
    assert iou((0, 0, 32, 32), (d, d, 32 + d, 32 + d)) >= 0.5 - 1e-12
    assert iou((0, 0, 32, 32), (4, 4, 36, 36)) > 0.5


def test_q12():
    assert 16 * 16 * 3 == 768 and 768 * 768 + 768 == 590_592
    assert 197 * 768 == 151_296 and 577 * 768 == 443_136
    assert round(577 / 197, 2) == 2.93 and round((577 / 197) ** 2, 2) == 8.58


def test_q13():
    assert round(4 * math.log(2), 2) == 2.77 and round(4 * math.log(2) / 512, 4) == 0.0054
    # two images share a caption: with huge logits on the matching block, those rows and columns reach ln 2
    n, scale = 6, 50.0
    emb_i = np.eye(n)
    emb_t = np.eye(n)
    emb_t[1] = emb_t[0]
    emb_i[1] = emb_i[0]
    logits = scale * emb_i @ emb_t.T
    def xent(m):
        m = m - m.max(1, keepdims=True)
        logp = m - np.log(np.exp(m).sum(1, keepdims=True))
        return -np.diag(logp)
    terms = np.concatenate([xent(logits), xent(logits.T)])
    assert np.allclose(sorted(terms)[-4:], math.log(2)) and np.all(terms[[2, 3, 4, 5, 8, 9, 10, 11]] < 1e-9)
    for m in (3, 5):
        assert math.log(m) > math.log(2)


def test_q14():
    n, f0 = 512, 1012.0
    x = np.sin(2 * np.pi * f0 * np.arange(FS) / FS)
    w = np.hanning(n + 1)[:-1]

    def estimates(hop):
        a, b = np.fft.rfft(w * x[1000 : 1000 + n]), np.fft.rfft(w * x[1000 + hop : 1000 + hop + n])
        out = {}
        for k in range(31, 35):
            centre = k * FS / n
            dev = np.angle(np.exp(1j * (np.angle(b[k] / a[k]) - 2 * np.pi * centre * hop / FS)))
            out[k] = round(centre + dev * FS / (2 * np.pi * hop), 1)
        return out

    assert [k * FS / n for k in (31, 34)] == [968.75, 1062.5] and round(abs(1062.5 - f0), 1) == 50.5
    assert set(estimates(128).values()) == {1012.0} and FS / (2 * 128) == 62.5
    assert estimates(160) == {31: 1012.0, 32: 1012.0, 33: 1012.0, 34: 1112.0} and FS / (2 * 160) == 50
    assert estimates(512)[32] == 1012.0 and estimates(512)[31] != 1012.0 and round(FS / (2 * 512), 1) == 15.6


def estimates(noise):
    rng = np.random.default_rng(0)
    t = np.arange(FS) / FS
    x = np.sin(2 * np.pi * 1003.0 * t + 0.7) + noise * rng.standard_normal(FS)
    w = np.hanning(NFFT + 1)[:-1]
    frames = np.stack([x[i : i + NFFT] * w for i in range(0, FS - NFFT + 1, HOP)])
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec).mean(0)
    k = int(np.argmax(mag))
    a, b, c = np.log(mag[k - 1 : k + 2])
    par = (k + 0.5 * (a - c) / (a - 2 * b + c)) * FS / NFFT
    ph = np.angle(spec[:, k])
    dev = np.angle(np.exp(1j * (ph[1:] - ph[:-1] - 2 * np.pi * k * HOP / NFFT)))
    pv = (k + dev.mean() * NFFT / (2 * np.pi * HOP)) * FS / NFFT
    whole = float(np.argmax(np.abs(np.fft.rfft(x * np.hanning(FS)))))
    return len(frames), k, k * FS / NFFT, par, pv, whole


def test_q15():
    res = [estimates(s) for s in (0.0, 0.1, 1.0)]
    assert all(r[0] == 97 and r[1] == 32 and r[2] == 1000.0 and r[5] == 1003.0 for r in res)
    assert [round(r[3], 2) for r in res] == [1003.24, 1003.24, 1003.23]
    assert [round(r[4], 3) for r in res] == [1003.0, 1003.001, 1003.012]
    assert round(10 * math.log10(0.5), 0) == -3
