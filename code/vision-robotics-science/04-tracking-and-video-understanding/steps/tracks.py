"""Ch. 4's tracking helpers: detections from a clip's truth, three trackers and their scores.
Chapter-local, not lab.

    detections(clip, miss=0.1, noise=0.5, seed=0) -> per frame (boxes (k, 4), true ids (k,))
    track(dets, cost="iou", motion=False, max_age=None) -> per frame {track id: box index}
    scores(dets, tracked, truth_count) -> misses, identity switches and MOTA
"""
import numpy as np
from lab.detection import hungarian, iou


def detections(clip, miss=0.1, noise=0.5, seed=0, visible=0.5):
    """Each ball's true box with Gaussian noise on its corners, dropped when less than
    `visible` of it shows or at random with probability miss; in a random order per frame."""
    rng = np.random.default_rng(seed)
    out = []
    for f in range(len(clip.frames)):
        keep = (clip.visible[f] >= visible) & (rng.random(len(clip.ids)) >= miss)
        ids = rng.permutation(clip.ids[keep])
        boxes = clip.boxes[f, ids] + rng.normal(0, noise, (len(ids), 4))
        out.append((boxes.astype(np.float32), ids))
    return out


def centre(b):
    return (np.asarray(b)[..., :2] + np.asarray(b)[..., 2:]) / 2


def track(dets, cost="iou", motion=False, max_age=None):
    """s03 to s06 in one function. Each track predicts its box (moved by its velocity times
    the frames since it was seen, if motion); tracks are matched to detections by nearest
    centre, greedily, or by Hungarian on 1 - IoU with zero overlap refused; a track unseen for
    more than max_age frames is no longer matched (never, if None); unmatched detections start
    tracks."""
    tracks, speed, age, out = [], [], [], []
    for boxes, _ in dets:
        frame, used = {}, set()
        alive = [t for t in range(len(tracks)) if max_age is None or age[t] <= max_age]
        if alive and len(boxes):
            pred = np.array([tracks[t] + (1 + age[t]) * speed[t] * motion for t in alive])
            if cost == "distance":
                pairs = []
                for i in range(len(alive)):
                    d = np.linalg.norm(centre(boxes) - centre(pred[i]), axis=1)
                    taken = {p[1] for p in pairs}
                    j = next((j for j in np.argsort(d) if j not in taken), None)
                    if j is not None:
                        pairs.append((i, int(j)))
            else:
                m = iou(pred, boxes)
                pairs = [(int(i), int(j)) for i, j in zip(*hungarian(1 - m), strict=True)
                         if m[i, j] > 0]
            for i, j in pairs:
                t = alive[i]
                used.add(j)
                speed[t] = (boxes[j] - tracks[t]) / (1 + age[t])
                frame[t], tracks[t], age[t] = j, boxes[j], -1
        age = [a + 1 for a in age]
        for j in sorted(set(range(len(boxes))) - used):
            frame[len(tracks)] = j
            tracks.append(boxes[j])
            speed.append(np.zeros(4))
            age.append(0)
        out.append(frame)
    return out


def scores(dets, tracked, truth_count):
    """CLEAR MOT counts against the truth ids carried by the detections: a miss for every true
    object not reported, an identity switch whenever an object's track id changes. Every
    detection here is a true ball, so there are no false positives."""
    last, misses, switches = {}, 0, 0
    for (_, ids), frame, n in zip(dets, tracked, truth_count, strict=True):
        misses += n - len(frame)
        for t, j in frame.items():
            obj = int(ids[j])
            if obj in last and last[obj] != t:
                switches += 1
            last[obj] = t
    total = sum(truth_count)
    return {"misses": misses, "switches": switches, "MOTA": 1 - (misses + switches) / total}
