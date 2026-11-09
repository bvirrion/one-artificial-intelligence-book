"""Exercise 3: frames a second, the budget per frame, and the frames in one 30-second window at a 10 ms stride."""
for frame_ms in (10, 20, 40):
    print(f"frames of {frame_ms} ms: {1000 // frame_ms:3} a second; at a real-time factor of 0.5 each"
          f" may take {frame_ms * 0.5:4.1f} ms on average, and none more than {frame_ms} ms")
print(f"a 30 s window at a 10 ms stride: {30_000 // 10:,} frames")
