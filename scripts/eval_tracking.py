"""Score single-robot tracking against reviewer-named robot tracks.

For every labeled video and every team with named tracks, the tracker is seeded
on that team's first labeled box and run at 10 samples per second. At each time
a reviewer placed the team, the tracked box is counted as:
  on    - its center lies inside that team's labeled box,
  other - its center lies inside another team's labeled box (a switch),
  off   - anywhere else, or the robot was reported lost.

    python -m scripts.eval_tracking --tracker locked Y6uT5ziHRJY 2EDHhlj1vQk kwYU2RU7V14
    python -m scripts.eval_tracking --tracker old --set val
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VAL = ["Y6uT5ziHRJY", "2EDHhlj1vQk", "kwYU2RU7V14"]
RATE = 10
TAG = None


def truth(video):
    """{team: {time: box}} from reviewer-named track fragments."""
    labels = ROOT / "data/match-labels" / video
    tracks = json.loads((labels / "tracks.json").read_text())["tracks"]
    named = {}
    for path in sorted(labels.glob("answers-*.json")):
        named.update({str(int(k)): str(v) for k, v in json.loads(path.read_text()).get("tracks", {}).items() if v})
    found = defaultdict(dict)
    for key, team in named.items():
        for time, box in tracks.get(key, ()):
            found[team][round(time, 1)] = np.asarray(box)
    return found


def frames(video, cache):
    """Yield (time, frame, native, robot boxes) at RATE samples per second."""
    from ultralytics import YOLO
    path = ROOT / "data/videos" / f"{video}.mp4"
    stored = cache / f"{video}.json"
    boxes = json.loads(stored.read_text()) if stored.is_file() else {}
    model = None if boxes else YOLO(ROOT / "models/robot.pt")
    cap = cv.VideoCapture(str(path))
    fps = cap.get(cv.CAP_PROP_FPS)
    step = max(1, round(fps / RATE))
    index = 0
    while True:
        if not cap.grab():
            break
        if index % step == 0:
            ok, native = cap.retrieve()
            if not ok:
                break
            h, w = native.shape[:2]
            scale = min(1, 960 / max(w, h))
            frame = cv.resize(native, (round(w * scale), round(h * scale)))
            time = round(index / fps, 1)
            if model is not None:
                found = model.predict(frame, imgsz=640, conf=.35, max_det=12, device="mps", verbose=False)[0]
                fw, fh = frame.shape[1], frame.shape[0]
                boxes[str(time)] = [[float(x0 / fw), float(y0 / fh), float(x1 / fw), float(y1 / fh)]
                                    for x0, y0, x1, y1, _, _ in found.boxes.data.cpu().numpy()]
            yield time, frame, native, [np.asarray(b) for b in boxes.get(str(time), [])]
        index += 1
    cap.release()
    if model is not None:
        cache.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps(boxes))


def inside(point, box, pad=.15):
    w, h = box[2] - box[0], box[3] - box[1]
    return box[0] - pad * w <= point[0] <= box[2] + pad * w and box[1] - pad * h <= point[1] <= box[3] + pad * h


def run(video, kind, cache, plates):
    from backend.locked_track import LockedTrack
    from backend.vision import PlateReader, TeamClassifier, TeamTrack
    labels = truth(video)
    teams = [t for t, rows in labels.items() if len(rows) >= 50]
    seeds = {team: min(labels[team].items()) for team in teams}
    shared = ROOT / "models/identity.pt"
    classifiers = {}
    for team in teams:
        try:
            # "old" reproduces the single-robot app: the roster is just this team.
            classifiers[team] = TeamClassifier(shared, "mps", team, [team] if kind == "old" else ())
        except StopIteration:
            classifiers[team] = None
    trackers, readers, results = {}, {}, {team: defaultdict(int) for team in teams}
    timeline = {team: [] for team in teams}
    for time, frame, native, robots in frames(video, cache):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        for team in teams:
            seed_time, seed_box = seeds[team]
            if time < seed_time:
                continue
            if team not in trackers:
                if kind == "old":
                    trackers[team] = TeamTrack(frame, gray, seed_box, None)
                    trackers[team].classify = classifiers[team]
                else:
                    trackers[team] = LockedTrack(frame, seed_box, classifiers[team])
                if plates:
                    readers[team] = PlateReader([team], every=RATE)
                box = seed_box
            else:
                anchor = None
                if plates and robots:
                    anchor = readers[team].check(native, robots, time).get(team)
                if kind == "old":
                    box = trackers[team].advance(frame, gray, robots, [], False, None, anchor)
                else:
                    box = trackers[team].step(frame, robots, anchor)
            timeline[team].append([time, None if box is None else [round(float(v), 4) for v in box]])
            if time not in labels[team]:
                continue
            tally = results[team]
            tally["labeled"] += 1
            if box is None:
                tally["lost"] += 1
                continue
            point = (np.asarray(box[:2]) + np.asarray(box[2:])) / 2
            if inside(point, labels[team][time]):
                tally["on"] += 1
            elif any(inside(point, labels[o][time], 0) for o in teams if o != team and time in labels[o]):
                tally["other"] += 1
            else:
                tally["off"] += 1
            seed_w = seeds[team][1][2] - seeds[team][1][0]
            tally["size_drift"] = max(tally["size_drift"], round(abs((box[2] - box[0]) / seed_w - 1), 2))
    out = ROOT / "runs/track-boxes" / TAG
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{video}.json").write_text(json.dumps(timeline))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*")
    parser.add_argument("--set", choices=["val", "train", "all"])
    parser.add_argument("--tracker", choices=["locked", "old"], default="locked")
    parser.add_argument("--plates", action="store_true")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/track-cache")
    parser.add_argument("--param", action="append", default=[], help="NAME=VALUE override for backend.locked_track")
    parser.add_argument("--tag", default=None, help="Folder name for saved box timelines")
    args = parser.parse_args()
    import backend.locked_track as locked
    for item in args.param:
        name, value = item.split("=")
        setattr(locked, name, type(getattr(locked, name))(value))
    global TAG
    TAG = args.tag or args.tracker
    labeled = sorted(p.parent.name for p in (ROOT / "data/match-labels").glob("*/tracks.json"))
    videos = args.videos or (VAL if args.set == "val" else [v for v in labeled if v not in VAL] if args.set == "train" else labeled)
    total = defaultdict(int)
    for video in videos:
        for team, tally in run(video, args.tracker, args.cache, args.plates).items():
            n = max(1, tally["labeled"])
            print(f"{video} {team:>6}  on {tally['on'] / n:5.0%}  other {tally['other'] / n:5.0%}  "
                  f"off {tally['off'] / n:5.0%}  lost {tally['lost'] / n:5.0%}  n {tally['labeled']}  "
                  f"size drift {tally['size_drift']:.0%}", flush=True)
            for key in ("labeled", "on", "other", "off", "lost"):
                total[key] += tally[key]
    n = max(1, total["labeled"])
    print(f"ALL  on {total['on'] / n:.1%}  other {total['other'] / n:.1%}  off {total['off'] / n:.1%}  "
          f"lost {total['lost'] / n:.1%}  n {total['labeled']}")


if __name__ == "__main__":
    main()
