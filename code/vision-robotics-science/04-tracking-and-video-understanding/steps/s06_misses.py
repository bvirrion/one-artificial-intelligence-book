"""Missed detections: one in ten is dropped. A track that finds no detection coasts, its box
moved by its velocity once per frame since it was last seen, for up to max_age frames."""
import numpy as np
from lab.detection import hungarian, iou
from lab.detscenes import make_clip
from tracks import detections


def link(dets, max_age=0):
    tracks, speed, age, out = [], [], [], []            # last box, velocity, frames unseen
    for boxes, _ in dets:
        frame, used = {}, set()
        alive = [t for t in range(len(tracks)) if age[t] <= max_age]
        if alive and len(boxes):
            pred = [tracks[t] + (1 + age[t]) * speed[t] for t in alive]
            m = iou(np.array(pred), boxes)
            for t, j in zip(*hungarian(1 - m), strict=True):
                if m[t, j] > 0:                         # no overlap: not the same ball
                    t, j = alive[t], int(j)
                    used.add(j)
                    speed[t] = (boxes[j] - tracks[t]) / (1 + age[t])
                    frame[t], tracks[t], age[t] = j, boxes[j], -1
        age = [a + 1 for a in age]
        for j in sorted(set(range(len(boxes))) - used):
            frame[len(tracks)] = j
            tracks.append(boxes[j])
            speed.append(np.zeros(4))
            age.append(0)
        out.append(frame)                               # {track: detection index}
    return out


clip = make_clip(30)
for max_age in (0, 5):
    for miss in (0.0, 0.1):
        dets = detections(clip, miss=miss, visible=0.0)
        tracked = link(dets, max_age)
        owners = {}
        for (_, ids), frame in zip(dets, tracked, strict=True):
            for t, j in frame.items():
                owners.setdefault(int(ids[j]), []).append(t)
        tracks = [set(owners[k]) for k in range(3)]
        shared = sorted((tracks[0] & tracks[1]) | (tracks[0] & tracks[2]) | (tracks[1] & tracks[2]))
        print(f"max_age {max_age}, miss {miss}: {len(set().union(*tracks))} tracks; ball 0, 1, 2"
              f" followed by {[len(t) for t in tracks]}; tracks on two balls: {shared}")
