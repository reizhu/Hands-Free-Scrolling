"""Evaluate hand-written baselines using train_pose.py's grouped folds."""

from __future__ import annotations

import json

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from baselines import image_classify, rule_classify
from pose import POSE_LABELS, REQUIRED_HAND, ROOT
from train_pose import GROUP_SECONDS


def main() -> None:
    y, groups, rule_pred, image_pred = [], [], [], []
    image_count = 0
    for label in POSE_LABELS:
        folder = ROOT / "data" / "landmarks" / label
        for path in sorted(folder.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            landmarks = data.get("landmarks")
            if data.get("type") == "video" or "frames" in data or not landmarks:
                continue
            if label in REQUIRED_HAND and data.get("handedness") != REQUIRED_HAND[label]:
                continue
            if "captured_at" in data:
                group = f"{label}:time:{int(data['captured_at'] // GROUP_SECONDS)}"
            else:
                try:
                    sample_num = int(str(data.get("sample", path.stem)).rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    sample_num = len(y)
                group = f"{label}:legacy-batch:{sample_num // 10}"
            y.append(data.get("label", label))
            groups.append(group)
            rule_pred.append(rule_classify(landmarks))
            image_path = ROOT / data["image"] if data.get("image") else None
            frame = cv2.imread(str(image_path)) if image_path and image_path.exists() else None
            image_pred.append(image_classify(frame, landmarks) if frame is not None else None)
            image_count += frame is not None

    y, groups, rule_pred = np.asarray(y), np.asarray(groups), np.asarray(rule_pred)
    classes = np.unique(y)
    folds = min(5, min(len(set(groups[y == c])) for c in classes))
    print(f"Dataset: {len(y)} labeled stills, {len(set(groups))} grouped folds")
    print("Rule baseline: fixed landmark geometry; no learned parameters")
    # No fit step exists for this baseline; aggregate predictions over the same
    # grouped held-out partitions used by the learned classifiers.
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=42)
    rule_oof = np.empty_like(rule_pred)
    image_oof = np.empty(len(y), dtype=object)
    for _, test in cv.split(np.zeros(len(y)), y, groups):
        rule_oof[test] = rule_pred[test]
        image_oof[test] = np.asarray(image_pred, dtype=object)[test]
    print(classification_report(y, rule_oof, labels=classes, zero_division=0))
    print("Rule confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y, rule_oof, labels=classes))
    print(f"Grouped CV rule accuracy: {np.mean(y == rule_oof):.3f}")
    print(f"Rule idle false triggers: {int(np.sum((y == 'idle') & (rule_oof != 'idle')))}/{int(np.sum(y == 'idle'))}")

    if image_count == len(y):
        image_oof = image_oof.astype(str)
        print("\nImage baseline: fixed HSV skin segmentation + contour heuristic; no training")
        print(classification_report(y, image_oof, labels=classes, zero_division=0))
        print("Image confusion matrix (rows=true, cols=pred):")
        print(confusion_matrix(y, image_oof, labels=classes))
        print(f"Grouped CV image accuracy: {np.mean(y == image_oof):.3f}")
        print(f"Image idle false triggers: {int(np.sum((y == 'idle') & (image_oof != 'idle')))}/{int(np.sum(y == 'idle'))}")
    else:
        print(f"\nImage baseline skipped: labeled source images found for {image_count}/{len(y)} samples.")
        print("Recapture labeled stills with capture.py to produce data/images for an image-only comparison.")


if __name__ == "__main__":
    main()
