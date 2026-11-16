"""Exercise 4: if every partial lands on the nearest multiple of 40 Hz, how far does each pitch
of the grammar's range, MIDI 48 to 84, move? The pitches that stay within a quarter of a
semitone, and the error at the bottom and the top of the range."""
import numpy as np

if __name__ == "__main__":
    pitches = np.arange(48, 85)
    f0 = 440 * 2 ** ((pitches - 69) / 12)
    error = 12 * np.log2(np.maximum(40 * np.round(f0 / 40), 40) / f0)
    print(f"mean error {np.mean(np.abs(error)):.2f} semitones over MIDI 48-84")
    print(f"MIDI 48 ({f0[0]:.1f} Hz): {error[0]:+.2f};  MIDI 84 ({f0[-1]:.1f} Hz): {error[-1]:+.2f}")
    close = pitches[np.abs(error) < 0.25]
    print(f"within a quarter semitone: {len(close)} of {len(pitches)}: {close.tolist()}")
