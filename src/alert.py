"""Rule-based safety alerts on top of a YOLO PPE detector, with worker tracking.

For every tracked worker (Person box) the engine checks, frame by frame:
  * a NO-Hardhat or NO-Safety Vest detection inside the worker's box
  * a machinery or vehicle box closer than `--prox` x worker height

A rule only raises an alert after it holds for `--persist` consecutive frames
on the same track ID. This suppresses one-frame false positives, which matters
for a real-time alert system. Each alert is written to an event log (JSON)
and drawn on the output image/video.

Usage:
    python src/alert.py --weights results/best.pt --source site.mp4
    python src/alert.py --weights results/best.pt --source photo.jpg
    python src/alert.py --weights results/best.pt --source 0 --show   # webcam
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

VIOLATIONS = {"no-hardhat": "no hardhat", "no-safety vest": "no safety vest"}
HAZARDS = {"machinery", "vehicle"}
PERSON = "person"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

GREEN, RED, AMBER, WHITE = (60, 180, 75), (40, 40, 220), (0, 165, 255), (255, 255, 255)


def center_inside(box, container, margin=0.1):
    x1, y1, x2, y2 = container
    w, h = x2 - x1, y2 - y1
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x1 - margin * w <= cx <= x2 + margin * w and y1 - margin * h <= cy <= y2 + margin * h


def box_gap(a, b):
    """Shortest distance between two boxes (0 if they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def parse(result, names):
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    xyxy = b.xyxy.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    ids = b.id.cpu().numpy().astype(int) if b.id is not None else range(-1, -len(cls) - 1, -1)
    return [
        {"box": [float(v) for v in xyxy[i]], "name": names[cls[i]].lower(),
         "conf": float(conf[i]), "id": int(tid)}
        for i, tid in enumerate(ids)
    ]


def check_rules(dets, prox):
    """Return {(worker_id, rule): (worker_box, conf)} for this frame."""
    persons = [d for d in dets if d["name"] == PERSON]
    viols = [d for d in dets if d["name"] in VIOLATIONS]
    hazards = [d for d in dets if d["name"] in HAZARDS]
    hits, used = {}, set()

    for p in persons:
        h = p["box"][3] - p["box"][1]
        for k, v in enumerate(viols):
            if center_inside(v["box"], p["box"]):
                hits[(p["id"], VIOLATIONS[v["name"]])] = (p["box"], v["conf"])
                used.add(k)
        for z in hazards:
            if box_gap(p["box"], z["box"]) < prox * h:
                hits[(p["id"], f"close to {z['name']}")] = (p["box"], z["conf"])

    # PPE violations seen without a matching Person box (e.g. head-only crops)
    for k, v in enumerate(viols):
        if k not in used:
            hits[(f"u{v['id']}", VIOLATIONS[v["name"]])] = (v["box"], v["conf"])
    return hits


def draw(frame, dets, active):
    for d in dets:
        if d["name"] in HAZARDS or d["name"] == "safety cone":
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, 2)
            cv2.putText(frame, d["name"], (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, AMBER, 1)
    flagged = defaultdict(list)
    for (wid, rule), (box, _) in active.items():
        flagged[(wid, tuple(int(v) for v in box))].append(rule)
    for d in dets:
        if d["name"] == PERSON and not any(k[0] == d["id"] for k in flagged):
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    for (wid, (x1, y1, x2, y2)), rules in flagged.items():
        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3)
        for j, r in enumerate(rules):
            cv2.putText(frame, r, (x1, y1 - 8 - 18 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)
    n = len(flagged)
    banner = f"ALERT: {n} worker(s) at risk" if n else "No active alerts"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), RED if n else GREEN, -1)
    cv2.putText(frame, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="results/best.pt")
    ap.add_argument("--source", required=True, help="image, video, folder or webcam index")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--prox", type=float, default=0.5, help="hazard distance threshold, in worker heights")
    ap.add_argument("--persist", type=int, default=None, help="frames a rule must hold (default 5 video, 1 image)")
    ap.add_argument("--out", type=Path, default=Path("results/alerts"))
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    src = Path(args.source)
    is_image = src.suffix.lower() in IMAGE_EXT or src.is_dir()
    persist = args.persist or (1 if is_image else 5)
    args.out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    names = model.names
    stream = (model.predict(source=args.source, stream=True, conf=args.conf, verbose=False) if is_image
              else model.track(source=args.source, stream=True, persist=True, conf=args.conf,
                               tracker="bytetrack.yaml", verbose=False))

    streak = defaultdict(int)
    events, writer, fps = [], None, 25.0
    if not is_image and not args.source.isdigit():
        cap = cv2.VideoCapture(args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

    for f, r in enumerate(stream):
        if is_image:
            streak.clear()
        dets = parse(r, names)
        hits = check_rules(dets, args.prox)
        for key in list(streak):
            if key not in hits:
                del streak[key]
        active = {}
        for key, val in hits.items():
            streak[key] += 1
            if streak[key] >= persist:
                active[key] = val
            if streak[key] == persist:
                events.append({
                    "frame": f, "time_s": round(f / fps, 2), "source": Path(r.path).name,
                    "worker_id": key[0] if isinstance(key[0], str) else int(key[0]),
                    "rule": key[1], "conf": round(val[1], 3),
                })

        frame = draw(r.orig_img.copy(), dets, active)
        if is_image:
            cv2.imwrite(str(args.out / Path(r.path).name), frame)
        else:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(args.out / "alerts.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if args.show:
            cv2.imshow("PPE alerts", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    (args.out / "events.json").write_text(json.dumps(events, indent=2))
    print(f"{len(events)} alert event(s) -> {args.out / 'events.json'}")
    by_rule = defaultdict(int)
    for e in events:
        by_rule[e["rule"]] += 1
    for rule, n in sorted(by_rule.items()):
        print(f"  {rule}: {n}")


if __name__ == "__main__":
    main()
