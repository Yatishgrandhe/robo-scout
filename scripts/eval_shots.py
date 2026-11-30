"""Per-robot shot counts from cached ball flights and a tracker's box timeline, against reviewer labels.

Each team is scored on its own, like a single-robot app run: a detector flight
counts for the team when its release starts from the team's tracked box.

    python -m scripts.eval_shots <flight cache dir> --tracker locked [videos...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backend.ball_flights as bf  # noqa: E402

TOL = .35


def released_from(flight, rows, reach=1.0):
    """True when the flight's back-projected release lies within `reach` box widths of the tracked box."""
    times = [r[0] for r in rows]
    t = flight["time"]
    x, y = flight["release_norm"]
    vx, vy = flight["velocity_norm"]
    best = None
    for delay in np.linspace(0, .2, 5):
        i = int(np.searchsorted(times, t - delay))
        for j in (i - 1, i):
            if 0 <= j < len(rows) and rows[j][1] is not None and abs(rows[j][0] - (t - delay)) <= .1:
                x0, y0, x1, y1 = rows[j][1]
                px, py = x - vx * delay, y - vy * delay
                d = np.hypot(max(x0 - px, 0, px - x1), max(y0 - .03 - py, 0, py - y1)) / max(.01, x1 - x0) + .4 * delay
                best = d if best is None else min(best, d)
    return best is not None and best <= reach


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flights", type=Path)
    parser.add_argument("videos", nargs="*")
    parser.add_argument("--tracker", default="locked")
    parser.add_argument("--reach", type=float, default=1.0)
    args = parser.parse_args()
    boxes_dir = ROOT / "runs/track-boxes" / args.tracker
    videos = args.videos or sorted(p.stem for p in boxes_dir.glob("*.json"))
    errors, rows_out = [], []
    for video in videos:
        cache = args.flights / f"{video}.json"
        if not cache.is_file() or not (boxes_dir / f"{video}.json").is_file():
            continue
        frames = [(t, [tuple(d) for d in ds]) for t, ds in json.loads(cache.read_text())]
        flights = bf.link_flights(frames)
        stats = json.loads((ROOT / "data/match-labels" / video / "stats.json").read_text())
        labeled = [l for l in stats["launches"] if l.get("launch")]
        timeline = json.loads((boxes_dir / f"{video}.json").read_text())
        for team, rows in timeline.items():
            mine = [f for f in flights if released_from(f, rows, args.reach)]
            truth = [l["time"] for l in labeled if str(l.get("team")) == team]
            if not truth and not mine:
                continue
            used, hit = set(), 0
            for f in mine:
                match = [i for i, t in enumerate(truth) if i not in used and abs(t - f["time"]) < TOL]
                if match:
                    used.add(min(match, key=lambda i: abs(truth[i] - f["time"])))
                    hit += 1
            error = abs(len(mine) - len(truth)) / max(1, len(truth))
            errors.append((error, len(truth)))
            print(f"{video} {team:>6}  app {len(mine):3d}  labeled {len(truth):3d}  matched {hit:3d}  count error {error:5.0%}")
    if errors:
        weighted = sum(e * n for e, n in errors) / max(1, sum(n for _, n in errors))
        print(f"ALL robots {len(errors)}  mean count error {np.mean([e for e, _ in errors]):.0%}  "
              f"shot-weighted {weighted:.0%}  within 20%: {sum(e <= .2 for e, _ in errors)}/{len(errors)}")


if __name__ == "__main__":
    main()


def distance(flight, box, delay):
    x, y = flight["release_norm"]
    vx, vy = flight["velocity_norm"]
    px, py = x - vx * delay, y - vy * delay
    x0, y0, x1, y1 = box
    return np.hypot(max(x0 - px, 0, px - x1), max(y0 - .03 - py, 0, py - y1)) / max(.01, x1 - x0) + .4 * delay


def credited(flight, rows, robots, reach, margin):
    """Our box is the release's nearest robot (by `margin` box widths) within `reach` widths."""
    times = [r[0] for r in rows]
    best = None
    for delay in np.linspace(0, .2, 5):
        t = round(flight["time"] - delay, 1)
        i = int(np.searchsorted(times, t))
        ours = next((rows[j][1] for j in (i - 1, i, i + 1) if 0 <= j < len(rows) and rows[j][1] is not None
                     and abs(rows[j][0] - t) <= .1), None)
        if ours is None:
            continue
        mine = distance(flight, ours, delay)
        others = [distance(flight, b, delay) for b in robots.get(str(t), ())
                  if not (b[0] <= (ours[0] + ours[2]) / 2 <= b[2] and b[1] <= (ours[1] + ours[3]) / 2 <= b[3])]
        nearest_other = min(others) if others else 9.
        if mine <= reach and mine + margin <= nearest_other:
            best = True
    return bool(best)


def attribution(flight_dir, tracker, reach, margin, videos=()):
    """On reviewer-labeled shots: share credited to the right robot, and wrongly to another tracked robot."""
    boxes_dir = ROOT / "runs/track-boxes" / tracker
    right = wrong = total = extra = 0
    for path in sorted(boxes_dir.glob("*.json")):
        video = path.stem
        if videos and video not in videos or not (flight_dir / f"{video}.json").is_file():
            continue
        frames = [(t, [tuple(d) for d in ds]) for t, ds in json.loads((flight_dir / f"{video}.json").read_text())]
        flights = bf.link_flights(frames)
        robots = json.loads((ROOT / "runs/track-cache" / f"{video}.json").read_text())
        timeline = json.loads(path.read_text())
        stats = json.loads((ROOT / "data/match-labels" / video / "stats.json").read_text())
        labeled = [l for l in stats["launches"] if l.get("launch") and str(l.get("team")) in timeline]
        for shot in labeled:
            match = [f for f in flights if abs(f["time"] - shot["time"]) < TOL]
            if not match:
                continue
            flight = min(match, key=lambda f: abs(f["time"] - shot["time"]))
            total += 1
            for team, rows in timeline.items():
                if credited(flight, rows, robots, reach, margin):
                    if team == str(shot["team"]):
                        right += 1
                    else:
                        wrong += 1
        # flights credited to some robot that no reviewer labeled: unknown, reported for scale
        extra += sum(any(credited(f, rows, robots, reach, margin) for rows in timeline.values()) for f in flights)
    return right, wrong, total, extra


def arc_back(flight, seconds=.5, steps=11):
    """Points along the flight's fitted arc, traced back from the first detection: [(delay, x, y)]."""
    pts = np.array(flight["flight"])
    t = pts[:, 0] - pts[0, 0]
    if len(pts) < 3:
        return [(0., *flight["release_norm"])]
    cy = np.polyfit(t, pts[:, 2], 2)
    cx = np.polyfit(t, pts[:, 1], 1)
    return [(d, float(np.polyval(cx, -d)), float(np.polyval(cy, -d))) for d in np.linspace(0, seconds, steps)]


def gap(x, y, box):
    x0, y0, x1, y1 = box
    return np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) / max(.01, x1 - x0)


def credited_arc(flight, rows, robots, reach, margin, seconds=.5):
    times = [r[0] for r in rows]
    mine_best, other_best = 9., 9.
    t0 = flight["flight"][0][0]
    for delay, x, y in arc_back(flight, seconds):
        t = round(t0 - delay, 1)
        i = int(np.searchsorted(times, t))
        ours = next((rows[j][1] for j in (i - 1, i, i + 1) if 0 <= j < len(rows) and rows[j][1] is not None
                     and abs(rows[j][0] - t) <= .1), None)
        if ours is None:
            continue
        mine_best = min(mine_best, gap(x, y, ours) + .3 * delay)
        for b in robots.get(str(t), ()):
            if not (b[0] <= (ours[0] + ours[2]) / 2 <= b[2] and b[1] <= (ours[1] + ours[3]) / 2 <= b[3]):
                other_best = min(other_best, gap(x, y, b) + .3 * delay)
    return mine_best <= reach and mine_best + margin <= other_best
