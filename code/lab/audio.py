"""Sound as arrays (Book 13, Part II): WAV files, levels, resampling, the STFT, mel features, Griffin-Lim.

A waveform is a float array in [-1, 1] at a sample rate sr. The defaults are speech's: 16 kHz, frames of
400 samples (25 ms) every 160 (10 ms), FFT size 512, 40 mel bands. The NumPy functions are the reference,
in float64; torch_stft and torch_log_mel compute the same features in torch, for training.

Conventions, fixed once for the whole book:
  stft    centred: the signal is padded by n_fft // 2 on each side by reflection, frame k starts at
          k * hop of the padded signal, so a signal of n samples has 1 + n // hop frames. The window is a
          periodic Hann of `win` samples, zero-padded in the middle of n_fft (as torch.stft does).
  mel     2595 log10(1 + f / 700); triangles of peak 1 between n_mels + 2 points spaced evenly in mel.
  log_mel natural log of the mel-weighted magnitude (not power), floored at 1e-5.
  dBFS    20 log10 of the RMS (or peak) against 1.0, so a full-scale sine is -3.01 dBFS RMS.
Sounds go to .lab-cache/sounds/generative-media/<NN-chapter>/, made when a step runs: sound_path().
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

from lab.runcache import ROOT, cache_dir

SR, N_FFT, WIN, HOP, N_MELS, FLOOR = 16000, 512, 400, 160, 40, 1e-5


def sound_path(chapter: str, name: str) -> Path:
    """Where a step of chapter `chapter` ("07-sound-as-data") writes the sound `name`; made if missing."""
    path = cache_dir() / "sounds" / "generative-media" / chapter / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _shown(path: Path) -> str:
    """The path as printed: relative to the cache (as .lab-cache/...) or the repository."""
    path = Path(path).resolve()
    for base, label in ((cache_dir().resolve(), ".lab-cache"), (ROOT, ".")):
        if path.is_relative_to(base):
            return f"{label}/{path.relative_to(base)}"
    return str(path)


def rms_dbfs(x) -> float:
    """RMS level in dB against full scale 1.0; -inf for silence."""
    rms = float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))
    return 20 * np.log10(rms) if rms > 0 else float("-inf")


def peak_dbfs(x) -> float:
    peak = float(np.max(np.abs(np.asarray(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(peak) if peak > 0 else float("-inf")


def snr_db(reference, estimate) -> float:
    """10 log10 of the reference's energy over the energy of the difference."""
    ref = np.asarray(reference, dtype=np.float64)
    err = ref - np.asarray(estimate, dtype=np.float64)
    noise = float(np.sum(err**2))
    return 10 * np.log10(float(np.sum(ref**2)) / noise) if noise > 0 else float("inf")


def write_wav(path, x, sr: int = SR) -> dict:
    """Mono 16-bit PCM. Samples beyond [-1, 1] are clipped and counted. Returns what describe() prints."""
    x = np.asarray(x, dtype=np.float64)
    clipped = int(np.sum(np.abs(x) > 1.0))
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, pcm)
    return {"path": _shown(path), "seconds": len(x) / sr, "rms_dbfs": rms_dbfs(np.clip(x, -1, 1)),
            "peak_dbfs": peak_dbfs(np.clip(x, -1, 1)), "clipped": clipped}


def describe(info: dict) -> str:
    """The one line a step prints for each file it writes."""
    return (f"wrote {info['path']}: {info['seconds']:.2f} s, RMS {info['rms_dbfs']:.1f} dBFS, "
            f"peak {info['peak_dbfs']:.1f} dBFS, {info['clipped']} clipped")


def read_wav(path) -> tuple[np.ndarray, int]:
    """(float32 samples in [-1, 1], sample rate); 16-bit PCM is divided by 32767."""
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        return (data.astype(np.float32) / 32767), sr
    return data.astype(np.float32), sr


def resample(x, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling with scipy's default anti-aliasing filter (a Kaiser-windowed FIR)."""
    ratio = Fraction(sr_out, sr_in)
    return signal.resample_poly(np.asarray(x, dtype=np.float64), ratio.numerator, ratio.denominator)


def hann(win: int = WIN, n_fft: int = N_FFT) -> np.ndarray:
    """Periodic Hann window of `win` samples, zero-padded in the middle of n_fft samples."""
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    left = (n_fft - win) // 2
    return np.pad(w, (left, n_fft - win - left))


def stft(x, n_fft: int = N_FFT, win: int = WIN, hop: int = HOP) -> np.ndarray:
    """Complex STFT, shape (n_fft // 2 + 1 bins, 1 + len(x) // hop frames)."""
    x = np.pad(np.asarray(x, dtype=np.float64), n_fft // 2, mode="reflect")
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(x[idx] * hann(win, n_fft), axis=1).T


def istft(spec, n_fft: int = N_FFT, win: int = WIN, hop: int = HOP, length: int | None = None):
    """Overlap-add inverse of stft: each frame is windowed again and the sum is divided by the
    sum of squared windows. Exact for an unmodified STFT wherever that sum is not zero."""
    frames = np.fft.irfft(np.asarray(spec).T, n=n_fft, axis=1) * hann(win, n_fft)
    n = n_fft + hop * (len(frames) - 1)
    out, norm = np.zeros(n), np.zeros(n)
    w2 = hann(win, n_fft) ** 2
    for k, frame in enumerate(frames):
        out[k * hop:k * hop + n_fft] += frame
        norm[k * hop:k * hop + n_fft] += w2
    out = np.divide(out, norm, out=np.zeros_like(out), where=norm > 1e-10)[n_fft // 2:]
    length = hop * (len(frames) - 1) if length is None else length
    return np.pad(out, (0, max(0, length - len(out))))[:length]


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 0.0,
                   fmax: float | None = None) -> np.ndarray:
    """(n_mels, n_fft // 2 + 1) triangles of peak 1, evenly spaced in mel from fmin to fmax."""
    fmax = sr / 2 if fmax is None else fmax
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rise, fall = (freqs - low) / (mid - low), (high - freqs) / (high - mid)
    return np.maximum(0.0, np.minimum(rise, fall))


def log_mel(x, sr: int = SR, n_mels: int = N_MELS, n_fft: int = N_FFT, win: int = WIN,
            hop: int = HOP, floor: float = FLOOR) -> np.ndarray:
    """(n_mels, frames): log of the mel-weighted STFT magnitude, floored at `floor`."""
    mel = mel_filterbank(sr, n_fft, n_mels) @ np.abs(stft(x, n_fft, win, hop))
    return np.log(np.maximum(mel, floor))


def torch_stft(x: torch.Tensor, n_fft: int = N_FFT, win: int = WIN, hop: int = HOP):
    """torch.stft with this module's conventions; x (..., n) -> complex (..., bins, frames)."""
    return torch.stft(x, n_fft, hop_length=hop, win_length=win, center=True, pad_mode="reflect",
                      window=torch.hann_window(win, periodic=True, dtype=x.dtype),
                      return_complex=True)


def torch_log_mel(x: torch.Tensor, sr: int = SR, n_mels: int = N_MELS, n_fft: int = N_FFT,
                  win: int = WIN, hop: int = HOP, floor: float = FLOOR) -> torch.Tensor:
    """log_mel in torch, differentiable: x (..., n) -> (..., n_mels, frames)."""
    bank = torch.as_tensor(mel_filterbank(sr, n_fft, n_mels), dtype=x.dtype)
    return torch.log(torch.clamp(bank @ torch_stft(x, n_fft, win, hop).abs(), min=floor))


def spectral_convergence(reference_mag, estimate_mag) -> float:
    """||reference - estimate|| / ||reference|| over the magnitudes (Frobenius norms)."""
    ref = np.asarray(reference_mag, dtype=np.float64)
    return float(np.linalg.norm(ref - np.asarray(estimate_mag)) / np.linalg.norm(ref))


def griffin_lim(mag, n_iter: int = 100, momentum: float = 0.0, seed: int = 0, length=None,
                n_fft: int = N_FFT, win: int = WIN, hop: int = HOP, log=None) -> np.ndarray:
    """A waveform whose STFT magnitude approaches `mag` (bins, frames), from random phases.

    Each pass keeps the given magnitude, inverts, and takes the phase of the result's STFT.
    momentum > 0 is the fast variant (Perraudin et al. 2013; 0.99 there). log(i, convergence),
    if given, is called after each pass with the spectral convergence of the current signal."""
    mag = np.asarray(mag, dtype=np.float64)
    length = hop * (mag.shape[1] - 1) if length is None else length
    phase = np.exp(2j * np.pi * np.random.default_rng(seed).random(mag.shape))
    previous = np.zeros_like(phase)
    for i in range(n_iter):
        rebuilt = stft(istft(mag * phase, n_fft, win, hop, length), n_fft, win, hop)
        if log is not None:
            log(i, spectral_convergence(mag, np.abs(rebuilt)))
        accelerated = rebuilt + momentum * (rebuilt - previous) if momentum else rebuilt
        previous = rebuilt
        phase = np.exp(1j * np.angle(accelerated))
    return istft(mag * phase, n_fft, win, hop, length)
