"""Non-identifying face quality statistics (size, blur, detection confidence)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Width buckets in pixels, exactly as specified for the MVP report.
SIZE_BUCKETS: list[tuple[str, float, float | None]] = [
    ("<40px", 0.0, 40.0),
    ("40-79px", 40.0, 80.0),
    ("80-111px", 80.0, 112.0),
    ("112-159px", 112.0, 160.0),
    (">=160px", 160.0, None),
]
BUCKET_LABELS = [label for label, _, _ in SIZE_BUCKETS]


def size_bucket(width_px: float) -> str:
    """Bucket label for a face bounding-box width in pixels."""
    w = float(width_px)
    for label, lo, hi in SIZE_BUCKETS:
        if w >= lo and (hi is None or w < hi):
            return label
    return SIZE_BUCKETS[0][0]


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "p10": None, "p90": None}
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "count": int(finite.size),
        "min": round(float(finite.min()), 3),
        "max": round(float(finite.max()), 3),
        "mean": round(float(finite.mean()), 3),
        "median": round(float(np.median(finite)), 3),
        "p10": round(float(np.percentile(finite, 10)), 3),
        "p90": round(float(np.percentile(finite, 90)), 3),
    }


class QualityAccumulator:
    """Collects only aggregate, non-identifying quality measurements."""

    def __init__(self) -> None:
        self.count = 0
        self.buckets: dict[str, int] = {label: 0 for label in BUCKET_LABELS}
        self._blur: list[float] = []
        self._det_score: list[float] = []
        self._widths: list[float] = []
        self._heights: list[float] = []

    def add(self, width_px: float, height_px: float, blur_laplacian: float, det_score: float) -> None:
        self.count += 1
        self.buckets[size_bucket(width_px)] += 1
        self._widths.append(float(width_px))
        self._heights.append(float(height_px))
        if math.isfinite(blur_laplacian):
            self._blur.append(float(blur_laplacian))
        if math.isfinite(det_score):
            self._det_score.append(float(det_score))

    def merge(self, other: "QualityAccumulator") -> None:
        self.count += other.count
        for key, value in other.buckets.items():
            self.buckets[key] = self.buckets.get(key, 0) + value
        self._blur.extend(other._blur)
        self._det_score.extend(other._det_score)
        self._widths.extend(other._widths)
        self._heights.extend(other._heights)

    def to_dict(self) -> dict[str, Any]:
        total = self.count
        return {
            "total_faces": total,
            "face_size_buckets": [
                {
                    "label": label,
                    "count": self.buckets.get(label, 0),
                    "ratio": round(self.buckets.get(label, 0) / total, 4) if total else 0.0,
                }
                for label in BUCKET_LABELS
            ],
            "blur_laplacian": _summary(self._blur),
            "det_score": _summary(self._det_score),
            "face_width_px": _summary(self._widths),
            "face_height_px": _summary(self._heights),
            "notes": {
                "blur_laplacian": "Laplacian variance on the 112x112 aligned face crop (higher = sharper).",
                "det_score": "Detector confidence only; completely separate from identity cosine similarity.",
                "filtering": "MVP records quality only; no faces are filtered by quality during search.",
            },
        }
