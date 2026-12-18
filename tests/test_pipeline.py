"""End-to-end search pipeline tests (fake engine + real FFmpeg for videos)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from facereel import pipeline
from facereel.config import load_config
from facereel.errors import ConfigError, FFmpegMissingError, ReferenceBuildError
from facereel.ffmpeg_utils import ffmpeg_status
from facereel.progress import NullProgress
from tests.conftest import BrightnessEngine, make_color_video, save_solid_image

HAS_FFMPEG = bool(ffmpeg_status()["available"])


def _write_ground_truth(path: Path) -> None:
    path.write_text(
        "filename,target_present,start_seconds,end_seconds\n"
        "white_strong.jpg,1,,\n"
        "gray_review.jpg,1,,\n"
        "black_none.jpg,0,,\n"
        "day/clip 片段.mp4,1,0.0,2.0\n"
        "day/clip 片段.mp4,1,4.0,6.0\n",
        encoding="utf-8",
    )


@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_full_search_images_videos_export_report(tmp_path, monkeypatch):
    ref_dir = tmp_path / "data" / "reference" / "person_001"
    images_dir = tmp_path / "data" / "images"
    videos_dir = tmp_path / "data" / "videos"
    save_solid_image(ref_dir / "ref.jpg", (320, 240), (255, 255, 255))
    save_solid_image(images_dir / "white_strong.jpg", (320, 240), (255, 255, 255))
    save_solid_image(images_dir / "gray_review.jpg", (320, 240), (128, 128, 128))
    save_solid_image(images_dir / "black_none.jpg", (320, 240), (0, 0, 0))
    (images_dir / "broken.jpg").write_bytes(b"broken")
    video = make_color_video(
        videos_dir / "day" / "clip 片段.mp4",
        [("white", 2.0), ("black", 2.0), ("gray", 2.0)],
        audio=True, size="320x240",
    )

    # white_similarity=1.0 => the white reference photo's face IS the template vector e0.
    monkeypatch.setattr(
        pipeline, "create_engine",
        lambda config, load=False, progress_cb=None: BrightnessEngine(white_similarity=1.0),
    )
    cfg = load_config(None, base_dir=tmp_path)
    out_dir = tmp_path / "output"
    outcome = pipeline.run_search(
        ref_dir, images_dir=images_dir, videos_dir=videos_dir, config=cfg,
        export_clips=True, sample_fps=2.0, merge_gap_seconds=2.0, minimum_hits=2,
        clip_padding_before=3.0, clip_padding_after=3.0,
        progress=NullProgress(),
    )
    data = outcome.data
    st = data["stats"]

    # ---- stats ----
    assert st["total_images"] == 4 and st["images_processed"] == 3 and st["images_failed"] == 1
    assert st["hit_images"] == 2 and st["strong_images"] == 1 and st["review_images"] == 1
    assert st["total_videos"] == 1 and st["videos_processed"] == 1 and st["videos_failed"] == 0
    assert st["hit_videos"] == 1 and st["candidate_segments"] == 2
    assert st["strong_segments"] == 1 and st["review_segments"] == 1
    assert st["images_faces_detected"] == 2 and st["video_faces_detected"] == 8
    assert st["total_faces_detected"] == 10
    assert st["sampled_frames"] == 12 and st["hit_frames"] == 8
    assert st["clips_exported"] == 1
    assert st["realtime_factor"] > 0
    assert st["total_processing_seconds"] > 0
    assert st["error_count"] == 1  # broken.jpg only

    # ---- run metadata / reference thumbnail ----
    run = data["run"]
    assert run["person_id"] == "person_001"
    assert run["reference"]["usable_photos"] == 1
    assert run["reference"]["thumbnail"] == "thumbnails/reference.jpg"
    assert (out_dir / "thumbnails" / "reference.jpg").is_file()
    assert run["engine"]["backend"] == "insightface"
    assert run["thresholds"]["model_key"] == "insightface_buffalo_l"
    assert run["thresholds"]["candidate_threshold"] == 0.35 and run["thresholds"]["strong_match_threshold"] == 0.50
    assert run["settings"]["export_clips"] is True
    assert "vector" not in run["reference"] and "embedding" not in run["reference"]
    assert "embedding_dim" in run["reference"]

    # ---- hits / segments ----
    img_by_file = {h["file"]: h for h in data["images"]}
    assert img_by_file["white_strong.jpg"]["level"] == "strong"
    assert img_by_file["white_strong.jpg"]["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert img_by_file["gray_review.jpg"]["level"] == "review"
    assert "black_none.jpg" not in img_by_file
    assert len(data["videos"]) == 1
    v = data["videos"][0]
    assert v["file"] == "day/clip 片段.mp4"
    segs = v["segments"]
    assert [s["level"] for s in segs] == ["strong", "review"]
    assert [s["hit_count"] for s in segs] == [4, 4]
    assert len(v["clip_ranges"]) == 1
    clip_rel = v["clip_ranges"][0]["file"]
    assert clip_rel and clip_rel.startswith("clips/") and clip_rel.endswith(".mp4")
    assert (out_dir / clip_rel).is_file() and (out_dir / clip_rel).stat().st_size > 5000
    assert all(s["clip"]["file"] == clip_rel for s in segs)
    assert all((out_dir / s["screenshot"]).is_file() for s in segs)
    assert len(list((out_dir / "videos").glob("*.jpg"))) == 2
    assert len(list((out_dir / "images").glob("*.jpg"))) == 2
    assert len(list((out_dir / "thumbnails" / "images").glob("*.jpg"))) == 2
    assert len(list((out_dir / "thumbnails" / "videos").glob("*.jpg"))) == 2

    # ---- report artefacts ----
    written = outcome.written
    for key in ("report_html", "results_json", "results_csv", "observations_json", "benchmark_json"):
        assert Path(written[key]).is_file(), key
    assert (out_dir / ".facereel_output").is_file()
    html = Path(written["report_html"]).read_text(encoding="utf-8")
    assert "person_001" in html and "day/clip 片段.mp4" in html and "white_strong.jpg" in html
    results = json.loads(Path(written["results_json"]).read_text(encoding="utf-8"))
    assert results["stats"]["total_faces_detected"] == 10
    assert results["images"][0]["file"] in {"gray_review.jpg", "white_strong.jpg"}
    assert len(results["videos"]) == 1 and len(results["videos"][0]["segments"]) == 2
    assert results["errors"][0]["file"] == "broken.jpg"
    assert results["performance"]["images_per_second"] > 0
    assert results["performance"]["video_realtime_factor"] > 0
    assert results["performance"]["peak_memory_mb"] > 0

    observations = json.loads(Path(written["observations_json"]).read_text(encoding="utf-8"))
    assert len(observations["images"]) == 4
    assert len(observations["videos"]) == 1 and len(observations["videos"][0]["frames"]) == 12
    assert observations["run"]["settings"]["merge_gap_seconds"] == 2.0
    assert observations["run"]["reference"]["usable_photos"] == 1
    assert all("embedding" not in json.dumps(o, ensure_ascii=False) for o in observations["images"])

    benchmark = json.loads(Path(written["benchmark_json"]).read_text(encoding="utf-8"))
    assert benchmark["mode"] == "search"
    assert benchmark["video_stats"]["sampled_frames"] == 12
    assert benchmark["image_stats"]["images_scanned"] == 4
    assert benchmark["face_size_distribution"]["total_faces"] == 10
    bucket_counts = {b["label"]: b["count"] for b in benchmark["face_size_distribution"]["buckets"]}
    # BrightnessEngine faces: white bbox width 100, gray bbox width 80.
    # 2 image faces + 4 white video frames + 4 gray video frames = 10, all in 80-111px.
    assert sum(bucket_counts.values()) == 10
    assert bucket_counts["80-111px"] == 10

    with open(written["results_csv"], encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4  # 2 images + 2 segments
    assert sorted(r["media_type"] for r in rows) == ["image", "image", "video", "video"]
    assert any(r["file"] == "day/clip 片段.mp4" and r["clip"] == clip_rel for r in rows)

    # ---- offline evaluation works on the saved observations, no re-inference ----
    from facereel.evaluation import evaluate_observations, load_ground_truth

    gt_path = tmp_path / "ground_truth.csv"
    _write_ground_truth(gt_path)
    gt = load_ground_truth(gt_path)
    eval_payload = evaluate_observations(observations, gt, [0.35, 0.50], source=str(written["observations_json"]))
    at_candidate = eval_payload["results"][0]
    # images: white TP, gray TP, black TN (true negative), broken unlabeled (not in GT)
    assert (at_candidate["images"]["tp"], at_candidate["images"]["fp"], at_candidate["images"]["tn"], at_candidate["images"]["fn"]) == (2, 0, 1, 0)
    assert at_candidate["images"]["f1"] == 1.0

    # ---- clean after run removes generated files, keeps marker ----
    from facereel.report import clean_outputs

    removed = clean_outputs(out_dir, confirm=True)
    assert removed and not (out_dir / "reports" / "index.html").exists()
    assert (out_dir / ".facereel_output").is_file()
    assert video.exists()  # source never touched


def test_pipeline_handles_missing_and_empty_directories(tmp_path, monkeypatch):
    ref_dir = tmp_path / "ref" / "person_001"
    save_solid_image(ref_dir / "ref.jpg", (320, 240), (255, 255, 255))
    empty_videos = tmp_path / "videos"
    empty_videos.mkdir()
    monkeypatch.setattr(pipeline, "create_engine", lambda config, load=False, progress_cb=None: BrightnessEngine())
    def _no_ffmpeg():
        raise FFmpegMissingError("ffmpeg missing (simulated)")

    monkeypatch.setattr(pipeline, "find_ffmpeg", _no_ffmpeg)
    monkeypatch.setattr(pipeline, "find_ffprobe", _no_ffmpeg)
    cfg = load_config(None, base_dir=tmp_path)
    outcome = pipeline.run_search(
        ref_dir, images_dir=tmp_path / "missing_images", videos_dir=empty_videos,
        config=cfg, progress=NullProgress(),
    )
    data = outcome.data
    assert data["stats"]["total_images"] == 0 and data["stats"]["hit_images"] == 0
    assert data["stats"]["total_videos"] == 0
    assert any(e["stage"] == "input" for e in data["errors"])
    assert any(e["stage"] == "ffmpeg" for e in data["errors"])
    assert Path(outcome.written["report_html"]).is_file()
    with open(outcome.written["results_csv"], encoding="utf-8-sig", newline="") as fh:
        assert list(csv.DictReader(fh)) == []


def test_pipeline_requires_at_least_one_media_dir(tmp_path):
    cfg = load_config(None, base_dir=tmp_path)
    with pytest.raises(ConfigError):
        pipeline.run_search(tmp_path, config=cfg)


def test_pipeline_fails_fast_on_bad_reference(tmp_path, monkeypatch):
    called = {"engine": False}

    def fail_engine(*a, **k):
        called["engine"] = True
        raise AssertionError("engine must not be loaded when reference dir is missing")

    monkeypatch.setattr(pipeline, "create_engine", fail_engine)
    cfg = load_config(None, base_dir=tmp_path)
    (tmp_path / "images").mkdir()
    with pytest.raises(ReferenceBuildError):
        pipeline.run_search(tmp_path / "no_such_ref", images_dir=tmp_path / "images", config=cfg)
    assert called["engine"] is False
