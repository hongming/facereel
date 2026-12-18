"""Report / CSV / JSON / clean_outputs tests with synthetic result data."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from facereel.quality import QualityAccumulator
from facereel.report import CSV_COLUMNS, clean_outputs, render_html, write_reports


def _sample_data() -> dict:
    quality = QualityAccumulator()
    quality.add(120, 140, 110.5, 0.99)
    quality.add(48, 48, 40.0, 0.90)
    seg = {
        "index": 1, "start_seconds": 1.0, "end_seconds": 3.5, "duration_seconds": 2.5,
        "hit_count": 4, "max_similarity": 0.812345, "avg_similarity": 0.71, "level": "strong",
        "level_label": "Strong Candidate", "level_label_zh": "高相似度候选", "review_reason": None,
        "best": {"timestamp": 2.0, "similarity": 0.812345, "bbox": [10.0, 20.0, 110.0, 140.0],
                 "face_width": 100, "face_height": 120, "det_score": 0.98765, "blur_laplacian": 99.5},
        "screenshot": "videos/vid_0001_seg_01.jpg", "thumbnail": "thumbnails/videos/vid_0001_seg_01.jpg",
        "clip": {"file": "clips/vid_0001_clip_01.mp4", "clip_start_seconds": 0.0, "clip_end_seconds": 6.5,
                 "clip_duration_seconds": 6.5, "source_start_seconds": 1.0, "source_end_seconds": 3.5,
                 "merged_segments": [1]},
    }
    image = {
        "file": "年会 照片.jpg", "abs_path": "/tmp/年会 照片.jpg", "width": 4000, "height": 3000,
        "faces_detected": 3, "similarity": 0.612345, "level": "strong", "level_label": "Strong Candidate",
        "level_label_zh": "高相似度候选", "bbox": [100.0, 200.0, 220.0, 340.0], "face_width": 120, "face_height": 140,
        "det_score": 0.99, "blur_laplacian": 110.5, "processing_seconds": 0.123,
        "thumbnail": "thumbnails/images/img_0001.jpg", "preview": "images/img_0001.jpg",
    }
    video = {
        "file": "片段 1.mp4", "abs_path": "/tmp/片段 1.mp4",
        "probe": {"duration_seconds": 10.0, "fps": 29.97, "width": 1920, "height": 1080, "rotation": 0,
                  "codec": "h264", "audio_present": True, "is_vfr": False},
        "segments": [seg], "clip_ranges": [{"clip_index": 1, "start_seconds": 0.0, "end_seconds": 6.5,
                                            "duration_seconds": 6.5, "segment_indices": [1],
                                            "file": "clips/vid_0001_clip_01.mp4", "error": None}],
        "error": None, "stats": {"sampled_frames": 20, "realtime_factor": 3.2},
    }
    return {
        "schema_version": 1,
        "generated_at": "2026-01-02T03:04:05+08:00",
        "run": {
            "mode": "search", "person_id": "person_001",
            "reference": {"person_id": "person_001", "usable_photos": 2, "aggregation": "mean_l2",
                          "embedding_dim": 512, "model_key": "insightface_buffalo_l",
                          "thumbnail": "thumbnails/reference.jpg"},
            "reference_summary": {"person_id": "person_001", "usable_photos": 2, "embedding_dim": 512,
                                  "model_key": "insightface_buffalo_l", "aggregation": "mean_l2"},
            "engine": {"backend": "insightface", "model_name": "InsightFace buffalo_l",
                       "model_key": "insightface_buffalo_l", "embedding_dim": 512,
                       "providers_requested": ["CPUExecutionProvider"], "providers_active": ["CPUExecutionProvider"],
                       "load_seconds": 1.2, "warmup_seconds": 0.1},
            "thresholds": {"model_key": "insightface_buffalo_l", "candidate_threshold": 0.35,
                           "strong_match_threshold": 0.50, "source": "config"},
            "settings": {"sample_fps": 2.0, "merge_gap_seconds": 2.0, "minimum_hits": 2,
                         "clip_padding_before": 3.0, "clip_padding_after": 3.0, "export_clips": True},
        },
        "stats": {"total_images": 4, "images_processed": 4, "images_failed": 0, "total_videos": 2,
                  "videos_processed": 2, "videos_failed": 0, "images_faces_detected": 5, "video_faces_detected": 7,
                  "total_faces_detected": 12, "hit_images": 1, "strong_images": 1, "review_images": 0,
                  "hit_videos": 1, "candidate_segments": 1, "strong_segments": 1, "review_segments": 0,
                  "clips_exported": 1, "sampled_frames": 20, "realtime_factor": 3.2,
                  "total_processing_seconds": 12.5},
        "images": [image], "videos": [video],
        "errors": [{"media_type": "image", "file": "broken.jpg", "stage": "decode", "error": "无法解码图片"}],
        "quality": quality.to_dict(),
        "performance": {"model_load_seconds": 1.2, "image_avg_processing_seconds": 0.123, "images_per_second": 8.1,
                        "video_realtime_factor": 3.2, "decode_wait_seconds": 0.4, "detect_seconds": 0.2,
                        "extract_seconds": 0.3, "match_seconds": 0.001, "peak_memory_mb": 512.0,
                        "video_seconds_processed": 10.0},
        "benchmark": {"schema_version": 1, "mode": "search", "performance": {"video_realtime_factor": 3.2}},
        "observations": {"images": [{"file": "年会 照片.jpg", "best": {"similarity": 0.612345}}],
                         "videos": [{"file": "片段 1.mp4", "frames": []}]},
    }


def test_write_reports_creates_all_artifacts(tmp_path):
    out = tmp_path / "output"
    data = _sample_data()
    written = write_reports(data, out)
    for key in ("report_html", "results_json", "results_csv", "observations_json", "benchmark_json"):
        assert Path(written[key]).is_file(), key

    results = json.loads((out / "reports" / "results.json").read_text(encoding="utf-8"))
    assert results["schema_version"] == 1
    assert results["stats"]["hit_images"] == 1
    assert results["images"][0]["file"] == "年会 照片.jpg"
    assert results["videos"][0]["segments"][0]["clip"]["file"].endswith(".mp4")
    assert results["errors"][0]["file"] == "broken.jpg"
    assert results["observations_file"] == "observations.json"
    assert results["quality"]["total_faces"] == 2
    json.loads((out / "reports" / "benchmark.json").read_text(encoding="utf-8"))

    obs = json.loads((out / "reports" / "observations.json").read_text(encoding="utf-8"))
    assert obs["schema_version"] == 1
    assert obs["run"]["engine"]["model_key"] == "insightface_buffalo_l"
    assert obs["run"]["settings"]["merge_gap_seconds"] == 2.0
    assert obs["images"][0]["file"] == "年会 照片.jpg"
    assert obs["videos"][0]["file"] == "片段 1.mp4"
    assert "no embeddings" in obs["notes"] or "cosine similarities only" in obs["notes"]

    html = (out / "reports" / "index.html").read_text(encoding="utf-8")
    assert "<title>FaceReel" in html
    assert "__REPORT_JSON__" not in html
    assert "年会 照片.jpg" in html
    assert "片段 1.mp4" in html
    # Fully offline: no external scripts/styles/fonts/images referenced.
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html, re.I)
    assert "<script src" not in html.lower()
    assert "<link" not in html.lower()
    assert "@import" not in html
    assert "cdn." not in html.lower()
    # Self-contained data block parses and matches.
    m = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S)
    assert m is not None
    embedded = json.loads(m.group(1))
    assert embedded["images"][0]["file"] == "年会 照片.jpg"
    assert embedded["stats"]["candidate_segments"] == 1


def test_csv_export_rows_and_encoding(tmp_path):
    out = tmp_path / "output"
    write_reports(_sample_data(), out)
    raw = (out / "reports" / "results.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel + Chinese filenames
    with open(out / "reports" / "results.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 2
    img, vid = rows
    assert img["media_type"] == "image" and img["level"] == "strong"
    assert img["file"] == "年会 照片.jpg"
    assert img["similarity"] == "0.612345"
    assert img["face_width"] == "120" and img["bbox"] == "100.0;200.0;220.0;340.0"
    assert img["thumbnail"] == "thumbnails/images/img_0001.jpg"
    assert vid["media_type"] == "video" and vid["file"] == "片段 1.mp4"
    assert vid["start_seconds"] == "1.0" and vid["end_seconds"] == "3.5"
    assert vid["duration_seconds"] == "2.5" and vid["hit_count"] == "4"
    assert vid["avg_similarity"] == "0.71"
    assert vid["screenshot"] == "videos/vid_0001_seg_01.jpg"
    assert vid["clip"] == "clips/vid_0001_clip_01.mp4"
    assert vid["best_timestamp_seconds"] == "2.0"


def test_empty_report_is_generated_without_errors(tmp_path):
    quality = QualityAccumulator().to_dict()
    data = {
        "generated_at": "2026-01-02T03:04:05+08:00",
        "run": {
            "mode": "search", "person_id": "person_empty",
            "reference": {"person_id": "person_empty", "usable_photos": 1, "aggregation": "mean_l2", "embedding_dim": 512},
            "engine": {"model_name": "Fake", "model_key": "fake", "providers_active": ["CPUExecutionProvider"], "load_seconds": 0.0},
            "thresholds": {"model_key": "fake", "candidate_threshold": 0.35, "strong_match_threshold": 0.5, "source": "config"},
            "settings": {"export_clips": False},
        },
        "stats": {"total_images": 0, "total_videos": 0, "total_faces_detected": 0, "hit_images": 0,
                  "hit_videos": 0, "candidate_segments": 0, "clips_exported": 0, "total_processing_seconds": 0.0},
        "images": [], "videos": [], "errors": [], "quality": quality,
        "performance": {"peak_memory_mb": 100.0},
        "benchmark": {"schema_version": 1, "mode": "search"},
        "observations": {"images": [], "videos": []},
    }
    written = write_reports(data, tmp_path / "output")
    html = Path(written["report_html"]).read_text(encoding="utf-8")
    assert '"images":[]' in html and '"videos":[]' in html
    with open(written["results_csv"], encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows == []
    results = json.loads(Path(written["results_json"]).read_text(encoding="utf-8"))
    assert results["images"] == [] and results["videos"] == []


def test_html_escaping_of_script_closing_tag_in_filename():
    data = _sample_data()
    evil = "</script><script>alert('x')</script>.jpg"
    data["images"][0]["file"] = evil
    data["images"][0]["abs_path"] = evil
    html = render_html(data)
    # The embedded JSON must not terminate its own script element.
    assert "</script><script>alert" not in html
    assert html.count("</script>") == 2  # data script + app script only
    m = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S)
    assert m is not None
    parsed = json.loads(m.group(1))
    assert parsed["images"][0]["file"] == evil
    # Client-side rendering uses textContent, never innerHTML with filenames.
    assert "innerHTML" not in html


def test_clean_outputs_requires_marker_and_preserves_inputs(tmp_path):
    out = tmp_path / "output"
    write_reports(_sample_data(), out)
    (out / ".facereel_output").write_text("marker\n", encoding="utf-8")
    (out / "images").mkdir(exist_ok=True)
    (out / "images" / "img_0001.jpg").write_bytes(b"x")
    (out / "clips").mkdir(exist_ok=True)
    (out / "clips" / "c.mp4").write_bytes(b"x")
    (out / "reports" / ".gitkeep").write_text("")
    (out / "notes.txt").write_text("keep me")
    data_dir = tmp_path / "data" / "images"
    data_dir.mkdir(parents=True)
    (data_dir / "original.jpg").write_bytes(b"original")

    with pytest.raises(ValueError):
        clean_outputs(out, confirm=False)

    removed = clean_outputs(out, confirm=True)
    assert removed
    assert not (out / "reports" / "index.html").exists()
    assert not (out / "reports" / "results.json").exists()
    assert not (out / "images" / "img_0001.jpg").exists()
    assert not (out / "clips" / "c.mp4").exists()
    # Safe things preserved.
    assert (out / ".facereel_output").exists()
    assert (out / "reports" / ".gitkeep").exists()
    assert (out / "notes.txt").exists()
    assert (data_dir / "original.jpg").read_bytes() == b"original"
    for sub in ("images", "videos", "clips", "thumbnails", "reports"):
        assert (out / sub).is_dir()

    # A directory without the FaceReel marker is refused outright.
    foreign = tmp_path / "family_photos"
    (foreign / "images").mkdir(parents=True)
    (foreign / "images" / "keep.jpg").write_bytes(b"precious")
    with pytest.raises(ValueError):
        clean_outputs(foreign, confirm=True)
    assert (foreign / "images" / "keep.jpg").read_bytes() == b"precious"
