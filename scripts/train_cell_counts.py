"""Train models/cell-count.pt: how many balls rest in a Hive Cell crop.

Reads answers-strong.json when present, otherwise two independent review passes (data/cell-counts/answers.json, written as
{"a": {sheet: {crop: count|null}}, "b": {...}}) for the crops drawn by
scripts.sample_cell_crops. A crop is used only where both passes agree. Counts
of 7 or more share one class. Whole videos in --val are held out.

    python -m scripts.train_cell_counts --val Y6uT5ziHRJY 2EDHhlj1vQk kwYU2RU7V14
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = 7


def label(count):
    return str(min(int(count), TOP))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data/cell-counts")
    parser.add_argument("--val", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--weights", default="yolo26s-cls.pt")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--balance", type=int, default=60,
                        help="Copy training crops of rarer counts until each class has at least this many")
    args = parser.parse_args()
    index = json.loads((args.data / "index.json").read_text())
    answers = json.loads((args.data / "answers.json").read_text())
    # A careful single pass on enlarged crops (answers-strong.json, {crop: count|null})
    # takes priority: on held-out Match 2 it matched a frame-by-frame count, while the
    # two quick passes undercounted full Cells.
    strong_path = args.data / "answers-strong.json"
    strong = json.loads(strong_path.read_text()) if strong_path.is_file() else None
    out = args.data / "cls"
    shutil.rmtree(out, ignore_errors=True)
    kept, disagreed, unknown = Counter(), 0, 0
    for sheet, crops in index.items():
        a, b = answers["a"].get(sheet, {}), answers["b"].get(sheet, {})
        for number, name in crops.items():
            x, y = (strong.get(number), strong.get(number)) if strong is not None else (a.get(number), b.get(number))
            if x is None or y is None:
                unknown += 1
                continue
            if x != y:
                disagreed += 1
                continue
            split = "val" if name.split("-")[0] in args.val or name.rsplit("-", 2)[0] in args.val else "train"
            target = out / split / label(x)
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy(args.data / "crops" / f"{name}.jpg", target / f"{name}.jpg")
            kept[(split, label(x))] += 1
    for split in ("train", "val"):
        for count in range(TOP + 1):
            (out / split / str(count)).mkdir(parents=True, exist_ok=True)
    # Full Cells are rare: repeat their training crops (flip augmentation varies the copies).
    for count in range(TOP + 1):
        folder = out / "train" / str(count)
        files = sorted(folder.glob("*.jpg"))
        for n in range(len(files), args.balance if files else 0):
            source = files[n % len(files)]
            shutil.copy(source, folder / f"{source.stem}-copy{n}.jpg")
    print("agreed", sum(kept.values()), "disagreed", disagreed, "unknown", unknown)
    print({k: v for k, v in sorted(kept.items())})
    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(data=str(out), imgsz=224, epochs=args.epochs, batch=32, device=args.device, workers=0,
                project=str(ROOT / "runs"), name="cell-count", exist_ok=True, fliplr=.5, hsv_h=.0)
    shutil.copy(ROOT / "runs/cell-count/weights/best.pt", ROOT / "models/cell-count.pt")
    print("Saved models/cell-count.pt")


if __name__ == "__main__":
    main()
