"""Offline evaluation tests: pure functions, no inference, no real people."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from facereel.errors import GroundTruthError
from facereel.evaluation import (
    compute_metrics,
    default_thresholds,
    evaluate_at_threshold,
    evaluate_observations,
    load_ground_truth,
)


def _img(file: str, sim: float | None) -> dict:
    return {"file": file, "error": None, "best": None if sim is None else {"similarity": sim}}


def _frame(ts: float, sim: float | None) -> dict:
    return {"timestamp": ts, "faces_detected": 0 if sim is None else 1, "best": None if sim is None else {"similarity": sim}}


def _video(file: str, duration: float, sims: list[float | None], fps: float = 2.0) -> dict:
    frames = [_frame(i / fps, s) for i, s in enumerate(sims)]
    return {"file": file, "error": None, "probe": {"duration_seconds": duration, "width": 320, "height": 240}, "frames": frames}


@pytest.fixture
def observations():
    # 20 frames at 2 fps (0.0 .. 9.5s). GT intervals: 2.0-4.0 and 7.0-8.0.
    clip_one = [0.10, 0.40, 0.55, 0.20, 0.60, 0.52, 0.38, 0.20, 0.30, 0.10,
                None, 0.45, 0.20, 0.25, 0.70, 0.40, 0.55, 0.30, 0.00, 0.10]
    negative = [0.10, 0.10, 0.10, 0.10, 0.60, 0.60, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
    whole = [0.10, 0.10, 0.60, 0.60, 0.10, 0.10]
    unlabeled = [0.99, 0.99, 0.99, 0.99]
    return {
        "run": {"settings": {"merge_gap_seconds": 2.0}, "engine": {"model_key": "insightface_buffalo_l"}},
        "images": [
            _img("a.jpg", 0.60), _img("b.jpg", 0.40), _img("c.jpg", 0.45),
            _img("d.jpg", 0.20), _img("e.jpg", None), _img("unlabeled.jpg", 0.99),
        ],
        "videos": [
            _video("day1/clip one.mp4", 10.0, clip_one),
            _video("negative.MP4", 6.0, negative),
            _video("whole.mov", 3.0, whole),
            _video("unlabeled.mp4", 2.0, unlabeled),
        ],
    }


@pytest.fixture
def gt_file(tmp_path) -> Path:
    p = tmp_path / "ground_truth.csv"
    p.write_text(
        "# human annotations for synthetic samples\n"
        "filename,target_present,start_seconds,end_seconds\n"
        "a.jpg,1,,\n"
        "b.jpg,1,,\n"
        "c.jpg,0,,\n"
        "d.jpg,0,,\n"
        "e.jpg,1,,\n"
        "clip one.mp4,1,2.0,4.0\n"
        "clip one.mp4,1,7.0,8.0\n"
        "negative.MP4,0,,\n"
        "whole.mov,1,,\n",
        encoding="utf-8",
    )
    return p


def test_load_ground_truth(gt_file):
    gt = load_ground_truth(gt_file)
    assert gt.images == {"a.jpg": True, "b.jpg": True, "c.jpg": False, "d.jpg": False, "e.jpg": True}
    assert set(gt.videos) == {"clip one.mp4", "negative.MP4", "whole.mov"}
    assert gt.videos["clip one.mp4"]["present"] is True
    assert gt.videos["clip one.mp4"]["intervals"] == [(2.0, 4.0), (7.0, 8.0)]
    assert gt.videos["negative.MP4"] == {"present": False, "intervals": []}
    assert gt.videos["whole.mov"]["intervals"] == [(None, None)]
    assert gt.warnings == []


def test_compute_metrics_and_zero_division():
    m = compute_metrics(2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["f1"] == pytest.approx(2 / 3, abs=1e-4)
    zero = compute_metrics(0, 0, 2, 3)
    assert zero["precision"] is None and zero["recall"] == 0.0 and zero["f1"] is None
    assert compute_metrics(0, 0, 0, 0) == {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "precision": None, "recall": None, "f1": None}


def test_evaluate_at_threshold_050(observations, gt_file):
    gt = load_ground_truth(gt_file)
    r = evaluate_at_threshold(observations, gt, 0.50, merge_gap_seconds=2.0)

    img = r["images"]
    assert (img["tp"], img["fp"], img["tn"], img["fn"]) == (1, 0, 2, 2)
    assert img["precision"] == pytest.approx(1.0) and img["recall"] == pytest.approx(1 / 3, abs=1e-4)
    assert img["f1"] == pytest.approx(0.5)
    assert r["unlabeled"] == {"images": 1, "videos": 1}

    fr = r["video_frames"]
    assert (fr["tp"], fr["fp"], fr["tn"], fr["fn"]) == (6, 3, 21, 8)
    assert fr["precision"] == pytest.approx(6 / 9, abs=1e-4)
    assert fr["recall"] == pytest.approx(6 / 14, abs=1e-4)
    assert fr["f1"] == pytest.approx(2 * (6 / 9) * (6 / 14) / ((6 / 9) + (6 / 14)), abs=1e-4)

    seg = r["video_segments"]
    # clip one: [1.0,2.5] overlaps [2,4] (TP); [7,8] overlaps [7,8] (TP)
    # negative: [2,2.5] FP; whole: [1,1.5] overlaps [0,3] TP
    assert (seg["tp"], seg["fp"], seg["tn"], seg["fn"]) == (3, 1, 0, 0)
    assert seg["precision"] == pytest.approx(0.75) and seg["recall"] == pytest.approx(1.0)
    assert seg["f1"] == pytest.approx(2 * 0.75 * 1.0 / 1.75, abs=1e-4)


def test_evaluate_at_threshold_040_boundaries(observations, gt_file):
    gt = load_ground_truth(gt_file)
    r = evaluate_at_threshold(observations, gt, 0.40, merge_gap_seconds=2.0)
    img = r["images"]
    # b.jpg has similarity exactly 0.40 -> predicted positive (inclusive threshold)
    assert (img["tp"], img["fp"], img["tn"], img["fn"]) == (2, 1, 1, 1)
    fr = r["video_frames"]
    # FP frames: 0.5 (0.40), 1.0 (0.55), 5.5 (0.45) in clip one + 2.0, 2.5 in negative = 5
    # TP frames: 2.0, 2.5, 7.0, 7.5, 8.0 (clip one) + 1.0, 1.5 (whole) = 7; FN: 3.0, 3.5, 4.0 (clip one) + 0,0.5,2,2.5 (whole) = 7
    assert (fr["tp"], fr["fp"], fr["tn"], fr["fn"]) == (7, 5, 19, 7)
    seg = r["video_segments"]
    # clip one: [0.5,2.5] TP, [5.5,8.0] (merge gap 2.0 joins 5.5->7.0) TP;
    # negative [2,2.5] FP; whole [1,1.5] TP => TP3 FP1
    assert (seg["tp"], seg["fp"], seg["tn"], seg["fn"]) == (3, 1, 0, 0)


def test_merge_gap_changes_segment_metrics(observations, gt_file):
    gt = load_ground_truth(gt_file)
    r = evaluate_at_threshold(observations, gt, 0.40, merge_gap_seconds=0.5)
    # clip one ranges: [0.5,1.0] FP, [2.0,2.5] TP, [5.5,5.5] FP, [7.0,8.0] TP
    # negative: [2.0,2.5] FP; whole: [1.0,1.5] TP  => TP3 FP3 FN0 TN0
    seg = r["video_segments"]
    assert (seg["tp"], seg["fp"], seg["tn"], seg["fn"]) == (3, 3, 0, 0)
    assert seg["precision"] == pytest.approx(0.5) and seg["recall"] == pytest.approx(1.0)


def test_high_threshold_all_null_metrics(observations, gt_file):
    gt = load_ground_truth(gt_file)
    r = evaluate_at_threshold(observations, gt, 0.75, merge_gap_seconds=2.0)
    assert (r["images"]["tp"], r["images"]["fp"], r["images"]["tn"], r["images"]["fn"]) == (0, 0, 2, 3)
    assert r["images"]["precision"] is None and r["images"]["recall"] == 0.0 and r["images"]["f1"] is None
    fr = r["video_frames"]
    assert (fr["tp"], fr["fp"], fr["tn"], fr["fn"]) == (0, 0, 24, 14)
    seg = r["video_segments"]
    # No predicted ranges: 2 GT intervals in clip one + 1 whole-video interval missed -> FN 3;
    # negative video with no predicted ranges -> TN 1.
    assert (seg["tp"], seg["fp"], seg["tn"], seg["fn"]) == (0, 0, 1, 3)
    assert seg["precision"] is None and seg["recall"] == 0.0 and seg["f1"] is None


def test_closed_interval_overlap_for_point_ranges(tmp_path):
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("filename,target_present,start_seconds,end_seconds\nv.mp4,1,5.0,6.0\n", encoding="utf-8")
    gt = load_ground_truth(gt_path)
    base_frames = [_frame(t, 0.1) for t in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]]
    for idx, expected in [(10, "TP"), (12, "TP"), (9, "FP")]:
        frames = [dict(f) for f in base_frames]
        frames[idx] = _frame(base_frames[idx]["timestamp"], 0.9)
        obs = {"images": [], "videos": [{"file": "v.mp4", "probe": {"duration_seconds": 8.0}, "frames": frames}]}
        seg = evaluate_at_threshold(obs, gt, 0.5, merge_gap_seconds=2.0)["video_segments"]
        if expected == "TP":
            assert (seg["tp"], seg["fp"], seg["fn"]) == (1, 0, 0), seg
        else:
            # point at 4.5s is outside [5,6]: predicted range FP, GT interval uncovered FN
            assert (seg["tp"], seg["fp"], seg["fn"]) == (0, 1, 1), seg


def test_two_predicted_ranges_over_one_gt_interval_count_two_tp(tmp_path):
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("filename,target_present,start_seconds,end_seconds\nv.mp4,1,0.0,10.0\n", encoding="utf-8")
    gt = load_ground_truth(gt_path)
    sims = [0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1]
    frames = [_frame(i * 0.5, s) for i, s in enumerate(sims)]
    obs = {"images": [], "videos": [{"file": "v.mp4", "probe": {"duration_seconds": 4.0}, "frames": frames}]}
    seg = evaluate_at_threshold(obs, gt, 0.5, merge_gap_seconds=1.0)["video_segments"]
    assert (seg["tp"], seg["fp"], seg["fn"]) == (2, 0, 0)
    assert seg["gt_intervals"] == 2  # TP + FN (each GT interval counted once)


def test_unmatched_gt_items_are_reported_and_counted(tmp_path, observations):
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text(
        "filename,target_present,start_seconds,end_seconds\n"
        "a.jpg,1,,\n"
        "missing image.jpg,1,,\n"
        "missing video.mp4,1,1.0,2.0\n"
        "missing neg.mp4,0,,\n",
        encoding="utf-8",
    )
    gt = load_ground_truth(gt_path)
    r = evaluate_at_threshold({"images": [_img("a.jpg", 0.9)], "videos": []}, gt, 0.5, 2.0)
    assert r["images"]["tp"] == 1 and r["images"]["fn"] == 1  # missing labeled image counts as FN
    assert r["video_segments"]["fn"] == 1  # missing labeled interval counts as FN
    assert r["video_segments"]["tn"] == 0  # missing negative video is not credited as TN
    assert any("missing video.mp4" in w for w in r["warnings"])
    assert any("missing image.jpg" in w for w in r["warnings"])


def test_evaluate_observations_payload(observations, gt_file):
    gt = load_ground_truth(gt_file)
    payload = evaluate_observations(observations, gt, [0.65, 0.40, 0.50, 0.50], source="unit-test")
    assert [r["threshold"] for r in payload["results"]] == [0.40, 0.50, 0.65]
    assert payload["merge_gap_seconds"] == 2.0
    assert payload["ground_truth"]["labeled_images"] == 5
    assert payload["ground_truth"]["labeled_videos"] == 3
    assert "video_segments" in payload["rules"] and "video_frames" in payload["rules"]
    assert "human annotations" in payload["disclaimer"]
    json.dumps(payload)  # serialisable


def test_invalid_thresholds_and_missing_files(tmp_path, observations, gt_file):
    gt = load_ground_truth(gt_file)
    with pytest.raises(ValueError):
        evaluate_observations(observations, gt, [])
    with pytest.raises(ValueError):
        evaluate_observations(observations, gt, [1.5])
    with pytest.raises(GroundTruthError):
        load_ground_truth(tmp_path / "nope.csv")
    bad_cols = tmp_path / "bad.csv"
    bad_cols.write_text("filename,target\nx.jpg,1\n")
    with pytest.raises(GroundTruthError):
        load_ground_truth(bad_cols)
    empty = tmp_path / "empty.csv"
    empty.write_text("filename,target_present,start_seconds,end_seconds\n# nothing\n")
    with pytest.raises(GroundTruthError):
        load_ground_truth(empty)


def test_invalid_rows_produce_warnings_not_crashes(tmp_path):
    p = tmp_path / "gt.csv"
    p.write_text(
        "filename,target_present,start_seconds,end_seconds\n"
        "ok.jpg,1,,\n"
        "weird.jpg,maybe,,\n"
        "badtime.mp4,1,5.0,2.0\n"
        "missingheader.mp4,1,3.0,\n"
        "good.mp4,1,1.0,2.0\n",
        encoding="utf-8",
    )
    gt = load_ground_truth(p)
    assert gt.images == {"ok.jpg": True}
    assert gt.videos["good.mp4"]["intervals"] == [(1.0, 2.0)]
    assert len(gt.warnings) == 3
    assert any("target_present" in w for w in gt.warnings)
    assert any("时间段无效" in w for w in gt.warnings)
    assert any("时间列不是数字" in w for w in gt.warnings)


def test_default_thresholds_include_configured_values(tmp_path):
    from facereel.config import load_config

    cfg = load_config(None, base_dir=tmp_path)
    values = default_thresholds(cfg, "insightface_buffalo_l")
    assert 0.35 in values and 0.50 in values and 0.20 in values and 0.80 in values
    assert all(0.2 <= v <= 0.8 for v in values)
