"""A motion model: each track moves at the velocity it had over its last two frames, and the
Hungarian assignment compares detections with where the tracks should be now."""
import numpy as np
from lab.detection import hungarian, iou
from lab.detscenes import make_clip
from tracks import detections


def link(dets):
    tracks, speed, out = [], [], []                     # last box and velocity of each track
    for boxes, _ in dets:
        frame, used = {}, set()
        if tracks:
            m = iou(np.array(tracks) + np.array(speed), boxes)     # predicted boxes
            for t, j in zip(*hungarian(1 - m), strict=True):
                t, j = int(t), int(j)
                if m[t, j] > 0:                         # no overlap: not the same ball
                    used.add(j)
                    frame[t], speed[t], tracks[t] = j, boxes[j] - tracks[t], boxes[j]
        for j in sorted(set(range(len(boxes))) - used):
            frame[len(tracks)] = j
            tracks.append(boxes[j])
            speed.append(np.zeros(4))
        out.append(frame)                               # {track: detection index}
    return out


dets = detections(make_clip(30), miss=0.0, visible=0.0)
tracked = link(dets)
print(f"detections per frame: {sorted({len(b) for b, _ in dets})}, all of them true")
for f in (18, 20, 21, 22, 23, 24, 30, 59):
    owner = {int(dets[f][1][j]): t for t, j in tracked[f].items()}
    print(f"frame {f:2d}: ball 0, 1, 2 followed by track {[owner[k] for k in range(3)]}")
