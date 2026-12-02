"""Download the Construction Site Safety dataset and write a YOLO data.yaml.

Dataset: "Construction Site Safety Image Dataset" (Roboflow export, CC BY 4.0),
mirrored on Kaggle as snehilsanyal/construction-site-safety-image-dataset-roboflow.

Usage:
    python src/prepare_data.py                    # download with kagglehub
    python src/prepare_data.py --root /path/css-data   # use a local copy
"""
import argparse
from pathlib import Path

import yaml

KAGGLE_ID = "snehilsanyal/construction-site-safety-image-dataset-roboflow"

# Class order of the Roboflow export. If the download ships its own data.yaml,
# its names take precedence over this list.
DEFAULT_NAMES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
    "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
]


def find_root(base: Path) -> Path:
    """Return the folder that contains train/images."""
    for p in [base, *base.rglob("*")]:
        if p.is_dir() and (p / "train" / "images").is_dir():
            return p
    raise FileNotFoundError(f"No 'train/images' folder found under {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, help="local dataset folder (skips download)")
    ap.add_argument("--out", type=Path, default=Path("data.yaml"))
    args = ap.parse_args()

    if args.root:
        base = args.root
    else:
        import kagglehub
        base = Path(kagglehub.dataset_download(KAGGLE_ID))
    root = find_root(base).resolve()

    names = DEFAULT_NAMES
    shipped = list(root.glob("*.yaml")) + list(root.parent.glob("*.yaml"))
    for y in shipped:
        cfg = yaml.safe_load(y.read_text())
        if isinstance(cfg, dict) and cfg.get("names"):
            n = cfg["names"]
            names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
            print(f"Using class names from {y}")
            break

    splits = {}
    for split, folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        if (root / folder / "images").is_dir():
            splits[split] = f"{folder}/images"
    if "val" not in splits:
        raise FileNotFoundError("No validation split ('valid/images') found")

    data = {"path": str(root), **splits, "names": dict(enumerate(names))}
    args.out.write_text(yaml.safe_dump(data, sort_keys=False))

    for split, rel in splits.items():
        n_img = len(list((root / rel).glob("*")))
        print(f"{split:>5}: {n_img} images")
    print(f"classes ({len(names)}): {names}")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
