"""Sample Hive Cell crops for a ball-count model and draw numbered review sheets.

Reads hand-marked Cell boxes from data/match-labels/cells.json. Every --every
seconds it saves the padded crop of each Cell to data/cell-counts/crops/ and
draws sheets of 20 numbered crops to data/cell-counts/sheets/. Reviewers write
data/cell-counts/answers-<sheet>-<reviewer>.json as {"<crop id>": count | null}.

    python -m scripts.sample_cell_crops --every 4
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from backend.hive_entries import cell_crop as crop  # same framing as the analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--every", type=float, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/cell-counts")
    args = parser.parse_args()
    cells = {k: v for k, v in json.loads((ROOT / "data/match-labels/cells.json").read_text()).items() if not k.startswith("_")}
    (args.out / "crops").mkdir(parents=True, exist_ok=True)
    index = []
    for video, boxes in sorted(cells.items()):
        cap = cv.VideoCapture(str(ROOT / "data/videos" / f"{video}.mp4"))
        duration = cap.get(cv.CAP_PROP_FRAME_COUNT) / cap.get(cv.CAP_PROP_FPS)
        for time in np.arange(1, min(duration, 175), args.every):
            cap.set(cv.CAP_PROP_POS_MSEC, time * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            for side, box in boxes.items():
                name = f"{video}-{side}-{time:06.1f}"
                cv.imwrite(str(args.out / "crops" / f"{name}.jpg"), crop(frame, box))
                index.append(name)
        print(video, len(index), flush=True)
    (args.out / "sheets").mkdir(exist_ok=True)
    sheets = {}
    for n in range(0, len(index), 20):
        names = index[n:n + 20]
        tiles = []
        for i, name in enumerate(names):
            image = cv.imread(str(args.out / "crops" / f"{name}.jpg"))
            cv.rectangle(image, (0, 0), (44, 22), (0, 0, 0), -1)
            cv.putText(image, str(n + i), (2, 17), cv.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            tiles.append(image)
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = f"sheet-{n // 20:03d}"
        cv.imwrite(str(args.out / "sheets" / f"{sheet}.jpg"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
        sheets[sheet] = {str(n + i): name for i, name in enumerate(names)}
    (args.out / "index.json").write_text(json.dumps(sheets, indent=1))
    print("crops", len(index), "sheets", len(sheets))


if __name__ == "__main__":
    main()
