"""Tracking by detection, simplest form: each track takes the detection nearest its last box,
greedily; a detection left over starts a new track. Scored frame by frame and by identity."""
import numpy as np
from lab.detscenes import make_clip
from tracks import centre, detections


def link(dets):
    tracks, out = [], []                                # tracks: last box of each track
    for boxes, _ in dets:
        frame, used = {}, set()
        for t, last in enumerate(tracks):
            d = np.linalg.norm(centre(boxes) - centre(last), axis=1)
            j = next((j for j in np.argsort(d) if j not in used), None)
            if j is not None:
                used.add(j)
                frame[t], tracks[t] = j, boxes[j]
        for j in sorted(set(range(len(boxes))) - used):
            frame[len(tracks)] = j
            tracks.append(boxes[j])
        out.append(frame)                               # {track: detection index}
    return out


dets = detections(make_clip(30), miss=0.0, visible=0.0)
tracked = link(dets)
print(f"detections per frame: {sorted({len(b) for b, _ in dets})}, all of them true")
for f in (18, 20, 21, 22, 23, 24, 30, 59):
    owner = {int(dets[f][1][j]): t for t, j in tracked[f].items()}
    print(f"frame {f:2d}: ball 0, 1, 2 followed by track {[owner[k] for k in range(3)]}")
