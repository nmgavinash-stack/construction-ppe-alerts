## Detection metrics (test split)

Model: `yolo26n.pt` fine-tuned for 50 epochs at 640px.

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
