"""Offline threshold evaluation against human annotations (no model inference)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import GroundTruthError
from .media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from .report import now_iso
from .video_search import hits_to_ranges

TRUE_VALUES = {"1", "true", "yes", "y", "t", "是"}
FALSE_VALUES = {"0", "false", "no", "n", "f", "否"}

RULES = {
    "images": (
        "File-level: an image is predicted positive when its highest face cosine similarity >= threshold. "
        "GT target_present true/false gives TP/FP/TN/FN."
    ),
    "video_frames": (
        "Sampled-frame level: each sampled frame is a sample. A frame is GT-positive if its real timestamp "
        "lies inside any [start_seconds, end_seconds] interval (closed interval, inclusive of endpoints) for "
        "a video marked target_present=1; target_present=0 means all frames are negative. A frame is predicted "
        "positive if its highest face cosine similarity >= threshold."
    ),
    "video_segments": (
        "Time-segment level: predicted-positive frame timestamps (similarity >= threshold) are merged when the "
        "consecutive gap <= run merge_gap_seconds (minimum_hits is NOT applied here; every merged range counts). "
        "A predicted range overlapping any GT interval (closed intervals; a single frame is [t,t]) is one TP; "
        "a range overlapping no GT interval is FP; each GT interval overlapped by no predicted range is FN; "
        "TN = labeled negative videos (target_present=0) with zero predicted ranges. Unlabeled videos are ignored."
    ),
    "threshold_usage": (
        "Thresholds here are plain cosine-similarity cut-offs applied offline to observations.json; "
        "candidate/strong levels and minimum_hits are report concepts and are not used as cut-offs in evaluation."
    ),
    "matching_files": "Observation files are matched to GT filenames by exact relative path first, then by basename or unique path suffix.",
}


def _parse_bool(value: Any) -> bool | None:
    text = str(value or "").strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return None


def _norm_key(value: str) -> str:
    key = value.strip().replace("\\", "/")
    while key.startswith("./"):
        key = key[2:]
    return key


@dataclass
class GroundTruth:
    images: dict[str, bool] = field(default_factory=dict)
    videos: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    rows: int = 0


def load_ground_truth(path: str | Path) -> GroundTruth:
    """Load data/ground_truth.csv (filename,target_present,start_seconds,end_seconds).

    Lines starting with '#' and blank lines are ignored. A video marked
    target_present=1 with empty time columns means the target appears in the
    whole video (filled with [0, duration] at evaluation time).
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise GroundTruthError(
            f"人工标注文件不存在: {p}\n请复制 data/ground_truth.example.csv 为 {p.name} 并按格式填写。"
        )
    try:
        raw_lines = p.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise GroundTruthError(f"无法读取标注文件: {exc}") from exc
    lines = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise GroundTruthError("标注文件为空（没有表头或数据行）。")
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise GroundTruthError("标注文件缺少表头。")
    header_map = {h.strip().lower(): h for h in reader.fieldnames if h is not None}
    required = ("filename", "target_present", "start_seconds", "end_seconds")
    missing = [c for c in required if c not in header_map]
    if missing:
        raise GroundTruthError(
            f"标注文件缺少列: {missing}。需要表头: filename,target_present,start_seconds,end_seconds"
        )

    gt = GroundTruth()
    for line_no, row in enumerate(reader, start=2):
        # line_no is approximate when comments exist; still useful for users.
        raw_name = (row.get(header_map["filename"]) or "").strip()
        if not raw_name:
            continue
        gt.rows += 1
        key = _norm_key(raw_name)
        present = _parse_bool(row.get(header_map["target_present"]))
        if present is None:
            gt.warnings.append(f"第 {line_no} 行 target_present 无法识别，已跳过: {raw_name}")
            continue
        start_raw = (row.get(header_map["start_seconds"]) or "").strip()
        end_raw = (row.get(header_map["end_seconds"]) or "").strip()
        suffix = Path(key).suffix.lower()
        has_span = bool(start_raw or end_raw)
        is_video = suffix in VIDEO_EXTENSIONS or (has_span and suffix not in IMAGE_EXTENSIONS)
        is_image = suffix in IMAGE_EXTENSIONS or (not has_span and suffix not in VIDEO_EXTENSIONS)

        if is_video and not (is_image and not has_span and suffix not in VIDEO_EXTENSIONS):
            entry = gt.videos.setdefault(key, {"present": False, "intervals": []})
            if not present:
                continue
            entry["present"] = True
            if has_span:
                try:
                    start = float(start_raw)
                    end = float(end_raw)
                except ValueError:
                    gt.warnings.append(f"第 {line_no} 行时间列不是数字，已跳过: {raw_name}")
                    continue
                if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
                    gt.warnings.append(
                        f"第 {line_no} 行时间段无效（需 0 <= start < end），已跳过: {raw_name} ({start_raw}–{end_raw})"
                    )
                    continue
                entry["intervals"].append((start, end))
            else:
                entry["intervals"].append((None, None))
        else:
            if key in gt.images and gt.images[key] != present:
                gt.warnings.append(f"图片 {key} 有多行冲突标注，采用最后一行的 target_present={present}")
            gt.images[key] = present

    if not gt.images and not gt.videos:
        raise GroundTruthError("标注文件中没有有效的标注行。")
    return gt


def _match_key(rel_file: str, table: dict[str, Any]) -> str | None:
    key = _norm_key(rel_file)
    if key in table:
        return key
    base = key.rsplit("/", 1)[-1]
    if base in table:
        return base
    suffix_matches = [k for k in table if key.endswith("/" + k)]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision is not None and recall is not None and (precision + recall) > 0) else None
    return {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _overlaps(a1: float, a2: float, b1: float, b2: float, eps: float = 1e-9) -> bool:
    """Closed-interval overlap; a point interval [t,t] overlaps [t,t]."""
    return a1 <= b2 + eps and a2 >= b1 - eps


def _similarity_of(sample: dict[str, Any]) -> float | None:
    best = sample.get("best") or None
    if not best:
        return None
    sim = best.get("similarity")
    return float(sim) if sim is not None else None


def evaluate_at_threshold(
    observations: dict[str, Any],
    gt: GroundTruth,
    threshold: float,
    merge_gap_seconds: float,
) -> dict[str, Any]:
    """Evaluate one cosine-similarity cut-off against GT. Pure function, no inference."""
    obs_images = observations.get("images") or []
    obs_videos = observations.get("videos") or []
    warnings: list[str] = []

    # ---- images ----
    itp = ifp = itn = ifn = 0
    unlabeled_images = 0
    seen_image_keys: set[str] = set()
    for obs in obs_images:
        key = _match_key(str(obs.get("file", "")), gt.images)
        if key is None:
            unlabeled_images += 1
            continue
        seen_image_keys.add(key)
        truth = gt.images[key]
        sim = _similarity_of(obs)
        pred = sim is not None and sim >= threshold
        if pred and truth:
            itp += 1
        elif pred and not truth:
            ifp += 1
        elif (not pred) and (not truth):
            itn += 1
        else:
            ifn += 1
    for key, truth in gt.images.items():
        if key not in seen_image_keys:
            warnings.append(f"标注中的图片未出现在本次 observations 中: {key}")
            if truth:
                ifn += 1  # missed labeled target

    # ---- videos ----
    ftp = ffp = ftn = ffn = 0          # frame level
    stp = sfp = stn = sfn = 0          # segment level
    unlabeled_videos = 0
    seen_video_keys: set[str] = set()

    for obs in obs_videos:
        key = _match_key(str(obs.get("file", "")), gt.videos)
        if key is None:
            unlabeled_videos += 1
            continue
        seen_video_keys.add(key)
        entry = gt.videos[key]
        probe = obs.get("probe") or {}
        duration = float(probe.get("duration_seconds") or 0.0)
        intervals: list[tuple[float, float]] = []
        for a, b in entry.get("intervals", []):
            if a is None or b is None:
                intervals.append((0.0, duration if duration > 0 else math.inf))
            else:
                intervals.append((float(a), float(b)))
        if entry.get("present") and not intervals:
            intervals.append((0.0, duration if duration > 0 else math.inf))
        frames = obs.get("frames") or []

        # Frame-level (sampled-frame classification).
        for fr in frames:
            ts = float(fr.get("timestamp", 0.0))
            truth = entry.get("present", False) and any(a - 1e-9 <= ts <= b + 1e-9 for a, b in intervals)
            sim = _similarity_of(fr)
            pred = sim is not None and sim >= threshold
            if pred and truth:
                ftp += 1
            elif pred and not truth:
                ffp += 1
            elif (not pred) and (not truth):
                ftn += 1
            else:
                ffn += 1

        # Segment-level (merged ranges vs GT intervals).
        hit_timestamps = [
            float(fr.get("timestamp", 0.0)) for fr in frames
            if (_similarity_of(fr) is not None and float(_similarity_of(fr)) >= threshold)  # type: ignore[arg-type]
        ]
        pred_ranges = hits_to_ranges(hit_timestamps, merge_gap_seconds)
        covered = [False] * len(intervals)
        for p_start, p_end in pred_ranges:
            matched_idx = [
                i for i, (g_start, g_end) in enumerate(intervals)
                if _overlaps(p_start, p_end, g_start, g_end)
            ]
            if matched_idx:
                stp += 1
                for i in matched_idx:
                    covered[i] = True
            else:
                sfp += 1
        if intervals:
            for flag in covered:
                if not flag:
                    sfn += 1
        elif not pred_ranges and not entry.get("present", False):
            stn += 1
        # target_present=1 without intervals only occurs when interval filling failed;
        # such a video is treated as absent-GT (no FN) but flagged below.
        if entry.get("present") and not intervals:
            warnings.append(f"视频 {key} 标为目标出现但缺少有效时间段，无法做时间段级匹配")

    for key, entry in gt.videos.items():
        if key in seen_video_keys:
            continue
        warnings.append(f"标注中的视频未出现在本次 observations 中: {key}")
        if entry.get("present"):
            raw = entry.get("intervals") or [(None, None)]
            sfn += len(raw)
            # Frame-level cannot be counted without sampled frames; it is skipped.

    image_metrics = compute_metrics(itp, ifp, itn, ifn)
    frame_metrics = compute_metrics(ftp, ffp, ftn, ffn)
    segment_metrics = compute_metrics(stp, sfp, stn, sfn)
    image_metrics.update({
        "predicted_positive": itp + ifp,
        "labeled": itp + ifp + itn + ifn,
    })
    frame_metrics.update({
        "predicted_positive": ftp + ffp,
        "labeled": ftp + ffp + ftn + ffn,
        "label": "tp/fp/tn/fn count sampled frames",
    })
    segment_metrics.update({
        "predicted_segments": stp + sfp,
        "gt_intervals": stp + sfn,
        "label": "tp/fp/fn count predicted ranges / GT intervals; tn counts negative videos",
    })
    return {
        "threshold": round(float(threshold), 4),
        "images": image_metrics,
        "video_frames": frame_metrics,
        "video_segments": segment_metrics,
        "unlabeled": {"images": unlabeled_images, "videos": unlabeled_videos},
        "warnings": sorted(set(warnings)),
    }


def default_thresholds(config: Any = None, model_key: str | None = None) -> list[float]:
    """Candidate sweep plus the run's configured thresholds (if available)."""
    values = {round(0.20 + 0.05 * i, 2) for i in range(13)}  # 0.20 .. 0.80
    if config is not None and model_key:
        entry = config.threshold_entry(model_key)
        if entry:
            values.add(round(float(entry["candidate_threshold"]), 4))
            values.add(round(float(entry["strong_match_threshold"]), 4))
    return sorted(values)


def evaluate_observations(
    observations: dict[str, Any],
    gt: GroundTruth,
    thresholds: list[float],
    *,
    merge_gap_seconds: float | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Run offline evaluation for several cut-offs on one observations payload."""
    if merge_gap_seconds is None:
        settings = (observations.get("run") or {}).get("settings") or {}
        merge_gap_seconds = float(settings.get("merge_gap_seconds", 2.0))
    if not thresholds:
        raise ValueError("至少需要一个阈值")
    thresholds = sorted({round(float(t), 4) for t in thresholds})
    for t in thresholds:
        if not -1.0 <= t <= 1.0:
            raise ValueError(f"阈值必须在 -1 到 1 之间: {t}")
    results = [evaluate_at_threshold(observations, gt, t, float(merge_gap_seconds)) for t in thresholds]
    return {
        "schema_version": 1,
        "generated_at": now_iso(),
        "source": source,
        "merge_gap_seconds": float(merge_gap_seconds),
        "ground_truth": {
            "labeled_images": len(gt.images),
            "labeled_videos": len(gt.videos),
            "rows": gt.rows,
            "warnings": list(gt.warnings),
        },
        "rules": RULES,
        "results": results,
        "disclaimer": (
            "These metrics are computed only from the human annotations you supplied. "
            "They describe performance on this labeled sample, not a general accuracy guarantee. "
            "With few or no labels (or no positive/negative examples), precision/recall/F1 may be null."
        ),
    }
