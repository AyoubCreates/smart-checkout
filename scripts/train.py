"""Train and evaluate YOLOv8s on GFSD, as in the two experiments of the README.

    python scripts/train.py --data path/to/ggcd.yaml --optimizer SGD     # Experiment 2 (final model)
    python scripts/train.py --data path/to/ggcd.yaml --optimizer AdamW   # Experiment 1 (baseline)

Both runs use lr0 = 0.01. Only the optimizer differs.
The Colab version with Google Drive checkpointing is notebooks/train_exp2_sgd.ipynb.
"""

import argparse
import json

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="dataset YAML with train/val/test splits")
    parser.add_argument("--optimizer", choices=["SGD", "AdamW"], default="SGD")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    name = f"gfsd_yolov8s_{args.optimizer.lower()}"
    model = YOLO("yolov8s.pt")  # COCO-pretrained
    model.train(
        data=args.data, epochs=args.epochs, imgsz=640, batch=args.batch, patience=10,
        optimizer=args.optimizer, lr0=0.01, momentum=0.937, seed=0,
        device=args.device, workers=2, project="runs", name=name, exist_ok=True,
    )

    best = YOLO(f"runs/{name}/weights/best.pt")
    metrics = best.val(data=args.data, split="test", imgsz=640, batch=16)
    summary = {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
