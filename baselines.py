"""Small, non-trained hand-pose baselines for comparison with learned models."""

from __future__ import annotations

import cv2
import numpy as np


def _points(landmarks):
    return np.asarray([
        [p["x"], p["y"]] if isinstance(p, dict) else [p.x, p.y]
        for p in landmarks
    ], dtype=np.float32)


def rule_classify(landmarks) -> str:
    """Classify using finger-extension geometry and fixed hand-written thresholds."""
    p = _points(landmarks)
    wrist = p[0]

    # A finger is extended when its tip is meaningfully farther from the wrist
    # than its middle joint. Ratios make this less sensitive to camera distance.
    finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
    extended = []
    for tip, middle in finger_pairs:
        d_tip = np.linalg.norm(p[tip] - wrist)
        d_mid = np.linalg.norm(p[middle] - wrist)
        extended.append(d_tip > d_mid * 1.12)

    thumb_tip, thumb_ip, index_mcp = p[4], p[3], p[5]
    thumb_extended = (
        np.linalg.norm(thumb_tip - wrist) > np.linalg.norm(thumb_ip - wrist) * 1.10
        and np.linalg.norm(thumb_tip - index_mcp) > 0.28 * np.linalg.norm(p[9] - wrist)
    )
    index, middle, ring, pinky = extended

    if thumb_extended and pinky and not index and not middle and not ring:
        return "shaka"
    if index and not ring and not pinky and not thumb_extended:
        return "scroll"  # index-only or index + middle
    return "idle"


def image_classify(frame, hand_landmarks) -> str:
    """A no-training HSV skin-mask/contour baseline on the hand image crop.

    Landmarks are used only to crop around the detected hand. The pose decision
    comes from skin pixels, contour convexity defects, and fingertip silhouette
    peaks. This intentionally simple baseline is sensitive to lighting/skin tone.
    """
    h, w = frame.shape[:2]
    p = _points(hand_landmarks)
    xs = np.clip((p[:, 0] * w).astype(int), 0, w - 1)
    ys = np.clip((p[:, 1] * h).astype(int), 0, h - 1)
    pad = max(12, int(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.18))
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return "idle"

    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Broad, fixed skin-color range; no samples are learned or fitted.
    mask = cv2.inRange(hsv, np.array([0, 25, 40]), np.array([25, 220, 255]))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "idle"
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < crop.shape[0] * crop.shape[1] * 0.04:
        return "idle"

    contour_area = max(cv2.contourArea(contour), 1.0)
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    defect_count = 0
    if hull_idx is not None and len(hull_idx) >= 4 and len(contour) >= 4:
        defects = cv2.convexityDefects(contour, hull_idx)
        if defects is not None:
            min_depth = max(crop.shape[:2]) * 256 * 0.035
            defect_count = sum(1 for d in defects[:, 0] if d[3] > min_depth)

    # Count prominent upward silhouette peaks, then use their horizontal
    # placement to distinguish central scroll fingers from outer shaka fingers.
    xcontour = contour[:, 0, 0]
    ycontour = contour[:, 0, 1]
    top = int(ycontour.min())
    peak_band = max(4, int(crop.shape[0] * 0.12))
    peak_x = np.sort(xcontour[ycontour <= top + peak_band])
    peak_groups = []
    for value in peak_x:
        if not peak_groups or value - peak_groups[-1][-1] > max(4, crop.shape[1] * 0.10):
            peak_groups.append([int(value)])
        else:
            peak_groups[-1].append(int(value))
    peaks = [int(np.mean(g)) for g in peak_groups if len(g) >= 2]

    # Shape cues are deliberately conservative: ambiguous silhouettes become idle.
    likely_fingers = max(len(peaks), min(5, defect_count + 1))
    if likely_fingers == 1:
        return "scroll"
    if likely_fingers == 2 and peaks:
        center = crop.shape[1] / 2
        outer = sum(abs(x - center) > crop.shape[1] * 0.28 for x in peaks)
        return "shaka" if outer >= 2 else "scroll"
    return "idle"
