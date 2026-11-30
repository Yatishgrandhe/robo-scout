"""At reviewer-labeled shot times, how often each tracked box is on its own robot vs on the shooter (when not the shooter).

    python scripts/switch_at_shots.py <tag> [train|val]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_tracking import VAL, inside, truth  # noqa: E402

tag, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "train")
on = wrong = checks = 0
for path in sorted((ROOT / "runs/track-boxes" / tag).glob("*.json")):
    video = path.stem
    if (video in VAL) != (split == "val"):
        continue
    timeline = json.loads(path.read_text())
    labels = truth(video)
    shots = [l for l in json.loads((ROOT / "data/match-labels" / video / "stats.json").read_text())["launches"] if l.get("launch")]
    for team, rows in timeline.items():
        boxes = {r[0]: r[1] for r in rows}
        for shot in shots:
            t = round(shot["time"], 1)
            box, mine = boxes.get(t), labels.get(team, {}).get(t)
            if box is None or mine is None:
                continue
            c = (np.asarray(box[:2]) + box[2:]) / 2
            checks += 1
            on += inside(c, mine)
            shooter = labels.get(str(shot.get("team")), {}).get(t)
            wrong += str(shot.get("team")) != team and shooter is not None and inside(c, shooter, 0)
print(f"{tag} {split}: at shot times on own robot {on / max(1, checks):.1%}, on another robot's shot {wrong / max(1, checks):.1%}, n {checks}")
