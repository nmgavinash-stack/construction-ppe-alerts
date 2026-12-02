"""Fine-tune a COCO-pretrained YOLO detector on construction-site PPE classes.

Writes results/metrics.md (overall and per-class mAP on the test split) and
copies the main training plots into results/ for the README.

Usage:
    python src/train.py --data data.yaml --model yolo26n.pt --epochs 50
"""
import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--model", default="yolo26n.pt", help="e.g. yolo26n.pt, yolo26s.pt, yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="ppe")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of training images to use (e.g. 0.5 for a quick CPU run)")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project="runs", name=args.name, exist_ok=True,
        patience=15, seed=0, plots=True, fraction=args.fraction,
    )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"

    cfg = yaml.safe_load(Path(args.data).read_text())
    split = "test" if "test" in cfg else "val"
    metrics = YOLO(best).val(data=args.data, split=split, imgsz=args.imgsz, plots=True,
                             project="runs", name=f"{args.name}_{split}", exist_ok=True)

    box = metrics.box
    names = metrics.names
    lines = [
        f"## Detection metrics ({split} split)",
        "",
        f"Model: `{args.model}` fine-tuned for {args.epochs} epochs at {args.imgsz}px"
        + (f" on {args.fraction:.0%} of the training images." if args.fraction < 1 else "."),
        "",
        "| Class | Precision | Recall | mAP@50 | mAP@50-95 |",
        "|---|---|---|---|---|",
    ]
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        lines.append(f"| {names[int(c)]} | {p:.3f} | {r:.3f} | {ap50:.3f} | {ap:.3f} |")
    lines.append(f"| **All** | **{box.mp:.3f}** | **{box.mr:.3f}** | **{box.map50:.3f}** | **{box.map:.3f}** |")

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    for f in ["results.png", "confusion_matrix_normalized.png", "val_batch0_pred.jpg", "BoxPR_curve.png", "PR_curve.png"]:
        src = run_dir / f
        if src.exists():
            shutil.copy(src, out / f)
    shutil.copy(best, out / "best.pt")
    print(f"\nbest weights: {best}  (copied to results/best.pt)")


if __name__ == "__main__":
    main()
