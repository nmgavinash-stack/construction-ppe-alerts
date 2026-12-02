# Construction-site PPE detection and real-time safety alerts

A computer-vision pipeline that detects personal protective equipment (PPE) and
hazards on construction sites, and turns raw detections into **worker-level
safety alerts** for images, recorded video or a live camera feed.

**Test-set performance (10 classes): mAP@50 = 0.720, mAP@50-95 = 0.425, precision = 0.856, recall = 0.666.**

It is a compact prototype of the image-based alerting layer used in
construction-safety monitoring: cameras mounted on cranes or drones feed a
detector, and a rule engine decides when a situation is dangerous enough to warn
the site team.

![Alert example: three workers flagged for missing safety vests](results/examples/example.jpg)

## What it does

1. **Detection:** a COCO-pretrained [Ultralytics YOLO26](https://docs.ultralytics.com/)
   model, fine-tuned on 10 construction-site classes: `Hardhat`, `NO-Hardhat`,
   `Safety Vest`, `NO-Safety Vest`, `Mask`, `NO-Mask`, `Person`, `Safety Cone`,
   `machinery`, `vehicle`.
2. **Tracking:** ByteTrack assigns a persistent ID to each worker across video frames.
3. **Alert rules** (per tracked worker):
   - a `NO-Hardhat` or `NO-Safety Vest` detection inside the worker's box
   - machinery or a vehicle closer than 0.5 × the worker's height (`--prox`)
4. **Temporal filtering:** a rule raises an alert only after it holds for
   N consecutive frames on the same worker (`--persist`, default 5), which
   suppresses one-frame false positives.
5. **Output:** an annotated image or video (red = worker at risk, green = compliant,
   amber = machinery) and a timestamped JSON event log that a dashboard or
   AR headset could consume.

## Results

YOLO26n fine-tuned for 50 epochs at 640 px on a Kaggle T4 GPU. Per-class results on the held-out test split ([`results/metrics.md`](results/metrics.md)):

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| Hardhat | 0.978 | 0.802 | 0.888 | 0.512 |
| Mask | 1.000 | 0.745 | 0.778 | 0.489 |
| NO-Hardhat | 0.820 | 0.561 | 0.560 | 0.289 |
| NO-Mask | 0.766 | 0.557 | 0.629 | 0.249 |
| NO-Safety Vest | 0.897 | 0.680 | 0.738 | 0.431 |
| Person | 0.840 | 0.736 | 0.824 | 0.538 |
| Safety Cone | 0.756 | 0.371 | 0.441 | 0.204 |
| Safety Vest | 0.896 | 0.850 | 0.865 | 0.503 |
| machinery | 0.837 | 0.841 | 0.869 | 0.656 |
| vehicle | 0.772 | 0.512 | 0.612 | 0.377 |
| **All** | **0.856** | **0.666** | **0.720** | **0.425** |

PPE-present classes (Hardhat, Safety Vest) and machinery are detected reliably (mAP@50 ≈ 0.87–0.89). The "absence" classes (NO-Hardhat 0.56, NO-Mask 0.63) and small objects (Safety Cone 0.44) are the weakest, which is why the alert engine adds temporal filtering and why a dedicated head/torso classifier is listed as the next step.

| Training curves | Normalised confusion matrix |
|---|---|
| ![](results/results.png) | ![](results/confusion_matrix_normalized.png) |

## Repository layout

```
src/prepare_data.py   download the dataset, write data.yaml
src/train.py          fine-tune YOLO, evaluate on the test split, export metrics/plots
src/alert.py          tracking + rule-based alert engine (image / video / webcam)
notebooks/train_colab.ipynb   one-click training on a free Colab GPU
results/              metrics, plots, example alert frames, trained weights
```

## Quick start

```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/train.py --model yolo26n.pt --epochs 50
python src/alert.py --weights results/best.pt --source site_video.mp4
```

Or open the notebook in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nmgavinash-stack/construction-ppe-alerts/blob/main/notebooks/train_colab.ipynb) (Runtime → T4 GPU), or upload `notebooks/train_kaggle.ipynb` to Kaggle Notebooks (GPU T4 x2, dataset added as input).

Example event-log entry:

```json
{"frame": 142, "time_s": 5.68, "source": "site_video.mp4",
 "worker_id": 7, "rule": "no hardhat", "conf": 0.81}
```

## Limitations and next steps

- PPE "absence" classes (`NO-Hardhat`) come straight from the detector; a
  head/torso crop classifier would be more robust for small, distant workers.
- Proximity is measured in image space. Crane- or drone-mounted cameras would
  allow ground-plane distances via homography.
- Next steps: restricted-zone rules (polygon geofences), fall-from-height cues,
  and pushing events to an AR headset or a coloured-light signalling system.

## Data and credits

- Dataset: *Construction Site Safety Image Dataset* (Roboflow export, CC BY 4.0),
  [Kaggle mirror](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow).
- Detector and tracker: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

Author: Avinash NMG
