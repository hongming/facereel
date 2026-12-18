"""CLI tests: parser, evaluate, clean, error exits, and full search/benchmark via fake engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from facereel import benchmark as benchmark_mod
from facereel import pipeline
from facereel.cli import build_parser, main
from facereel.ffmpeg_utils import ffmpeg_status
from tests.conftest import BrightnessEngine, make_color_video, save_solid_image

HAS_FFMPEG = bool(ffmpeg_status()["available"])
PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _temp_config(tmp_path: Path) -> Path:
    data = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    data["output"]["dir"] = str(tmp_path / "output")
    data["models"]["root"] = str(tmp_path / "models" / "insightface")
    data["models"]["opencv"]["yunet_model"] = str(tmp_path / "models" / "opencv" / "yunet.onnx")
    data["models"]["opencv"]["sface_model"] = str(tmp_path / "models" / "opencv" / "sface.onnx")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


class TestParser:
    def test_documented_search_invocations(self):
        p = build_parser()
        a = p.parse_args(["search", "--reference", "data/reference/person_001", "--images", "data/images"])
        assert a.command == "search" and a.videos is None and a.export_clips is False and a.sample_fps is None
        b = p.parse_args([
            "search", "--reference", "data/reference/person_001", "--images", "data/images",
            "--videos", "data/videos", "--export-clips", "--sample-fps", "5",
            "--candidate-threshold", "0.32", "--strong-match-threshold", "0.48",
        ])
        assert b.videos == "data/videos" and b.export_clips is True and b.sample_fps == 5.0
        assert b.candidate_threshold == 0.32 and b.strong_match_threshold == 0.48

    @pytest.mark.parametrize("fps", [1, 2, 5, 10])
    def test_supported_sample_fps_choices(self, fps):
        a = build_parser().parse_args(["search", "--reference", "r", "--videos", "v", "--sample-fps", str(fps)])
        assert a.sample_fps == float(fps)

    def test_unsupported_sample_fps_rejected(self):
        with pytest.raises(SystemExit) as ei:
            build_parser().parse_args(["search", "--reference", "r", "--videos", "v", "--sample-fps", "3"])
        assert ei.value.code == 2

    def test_benchmark_defaults(self):
        a = build_parser().parse_args(["benchmark", "--videos", "data/videos"])
        assert a.command == "benchmark" and a.duration == 60.0 and a.reference is None and a.json is False

    def test_clean_requires_yes_flag_optional(self):
        a = build_parser().parse_args(["clean"])
        assert a.yes is False


def test_search_without_media_dir_returns_2(capsys):
    rc = main(["search", "--reference", "data/reference/person_001"])
    assert rc == 2
    assert "--images" in capsys.readouterr().out


def test_search_missing_reference_fails_fast_without_loading_engine(tmp_path, capsys):
    (tmp_path / "images").mkdir()
    rc = main(["search", "--reference", str(tmp_path / "no_such_ref"), "--images", str(tmp_path / "images")])
    assert rc == 2
    out = capsys.readouterr().out
    assert "参考人物注册失败" in out or "不存在" in out


def test_evaluate_command_reads_observations_and_writes_json(tmp_path, capsys):
    obs = {
        "schema_version": 1,
        "run": {"engine": {"model_key": "insightface_buffalo_l"}, "settings": {"merge_gap_seconds": 2.0}},
        "images": [
            {"file": "a.jpg", "error": None, "best": {"similarity": 0.61}},
            {"file": "b.jpg", "error": None, "best": {"similarity": 0.41}},
            {"file": "c.jpg", "error": None, "best": {"similarity": 0.10}},
        ],
        "videos": [
            {"file": "v.mp4", "error": None, "probe": {"duration_seconds": 6.0},
             "frames": [
                 {"timestamp": 0.0, "best": {"similarity": 0.10}},
                 {"timestamp": 0.5, "best": {"similarity": 0.62}},
                 {"timestamp": 1.0, "best": {"similarity": 0.62}},
                 {"timestamp": 1.5, "best": {"similarity": 0.10}},
                 {"timestamp": 2.0, "best": {"similarity": 0.10}},
                 {"timestamp": 2.5, "best": {"similarity": 0.10}},
             ]},
        ],
    }
    obs_path = tmp_path / "observations.json"
    obs_path.write_text(json.dumps(obs), encoding="utf-8")
    gt_path = tmp_path / "ground_truth.csv"
    gt_path.write_text(
        "filename,target_present,start_seconds,end_seconds\n"
        "a.jpg,1,,\nb.jpg,1,,\nc.jpg,0,,\nv.mp4,1,0.5,1.0\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    out_path = out_dir / "reports" / "evaluation.json"
    rc = main([
        "evaluate", "--observations", str(obs_path), "--ground-truth", str(gt_path),
        "--thresholds", "0.35,0.5", "--output", str(out_dir), "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert [r["threshold"] for r in payload["results"]] == [0.35, 0.5]
    assert out_path.is_file()
    at_035 = payload["results"][0]
    # images: a TP, b TP (0.41 >= 0.35), c TN; v.mp4: one range [0.5,1.0] overlaps GT -> TP
    assert (at_035["images"]["tp"], at_035["images"]["fp"], at_035["images"]["tn"], at_035["images"]["fn"]) == (2, 0, 1, 0)
    assert at_035["images"]["f1"] == 1.0
    assert at_035["video_frames"]["tp"] == 2 and at_035["video_frames"]["fn"] == 0
    assert at_035["video_segments"]["tp"] == 1 and at_035["video_segments"]["fn"] == 0
    at_050 = payload["results"][1]
    assert at_050["images"]["tp"] == 1 and at_050["images"]["fn"] == 1

    # Human-readable table path also works.
    rc2 = main([
        "evaluate", "--observations", str(obs_path), "--ground-truth", str(gt_path),
        "--thresholds", "0.5", "--output", str(out_path),
    ])
    assert rc2 == 0
    assert "离线阈值评估" in capsys.readouterr().out


def test_evaluate_command_missing_ground_truth_returns_2(tmp_path, capsys):
    obs = tmp_path / "observations.json"
    obs.write_text(json.dumps({"images": [], "videos": [], "run": {}}), encoding="utf-8")
    rc = main(["evaluate", "--observations", str(obs), "--ground-truth", str(tmp_path / "nope.csv")])
    assert rc == 2
    assert "不存在" in capsys.readouterr().out


def test_clean_command_refuses_foreign_dir_and_cleans_marked_output(tmp_path, capsys):
    foreign = tmp_path / "photos"
    (foreign / "images").mkdir(parents=True)
    (foreign / "images" / "keep.jpg").write_bytes(b"precious")
    rc = main(["clean", "--output", str(foreign), "--yes"])
    assert rc == 2
    assert "拒绝清理" in capsys.readouterr().out
    assert (foreign / "images" / "keep.jpg").read_bytes() == b"precious"

    out = tmp_path / "output"
    (out / "reports").mkdir(parents=True)
    (out / "reports" / "index.html").write_text("<html>old</html>", encoding="utf-8")
    (out / "images").mkdir()
    (out / "images" / "a.jpg").write_bytes(b"x")
    (out / ".facereel_output").write_text("marker", encoding="utf-8")
    rc2 = main(["clean", "--output", str(out), "--yes"])
    assert rc2 == 0
    assert not (out / "reports" / "index.html").exists()
    assert not (out / "images" / "a.jpg").exists()
    assert (out / ".facereel_output").exists()
    assert "已清理" in capsys.readouterr().out


def test_clean_command_cancel_without_yes(tmp_path, monkeypatch, capsys):
    out = tmp_path / "output"
    (out / "reports").mkdir(parents=True)
    (out / "reports" / "index.html").write_text("x", encoding="utf-8")
    (out / ".facereel_output").write_text("marker", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    rc = main(["clean", "--output", str(out)])
    assert rc == 0
    assert "已取消" in capsys.readouterr().out
    assert (out / "reports" / "index.html").exists()


@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_search_cli_end_to_end_with_fake_engine(tmp_path, monkeypatch, capsys):
    cfg_path = _temp_config(tmp_path)
    ref_dir = tmp_path / "reference" / "person_007"
    images_dir = tmp_path / "images"
    videos_dir = tmp_path / "videos"
    save_solid_image(ref_dir / "ref.jpg", (320, 240), (255, 255, 255))
    save_solid_image(images_dir / "合影 one.jpg", (320, 240), (255, 255, 255))
    save_solid_image(images_dir / "gray.jpg", (320, 240), (128, 128, 128))
    make_color_video(videos_dir / "clip.mp4", [("white", 2.0), ("black", 2.0), ("gray", 2.0)], audio=True)

    monkeypatch.setattr(
        pipeline, "create_engine",
        lambda config, load=False, progress_cb=None: BrightnessEngine(white_similarity=1.0),
    )
    rc = main([
        "search", "--config", str(cfg_path),
        "--reference", str(ref_dir), "--images", str(images_dir), "--videos", str(videos_dir),
        "--sample-fps", "2", "--export-clips", "--plain",
    ])
    out = capsys.readouterr().out
    assert rc == 0, out[-2000:]
    assert "检索完成" in out
    report_dir = tmp_path / "output" / "reports"
    for name in ("index.html", "results.json", "results.csv", "benchmark.json", "observations.json"):
        assert (report_dir / name).is_file(), name
    results = json.loads((report_dir / "results.json").read_text(encoding="utf-8"))
    stats = results["stats"]
    assert stats["hit_images"] == 2 and stats["hit_videos"] == 1
    assert stats["candidate_segments"] == 2 and stats["clips_exported"] == 1
    assert results["run"]["person_id"] == "person_007"
    assert results["run"]["thresholds"]["candidate_threshold"] == 0.35
    assert "person_007" in (report_dir / "index.html").read_text(encoding="utf-8")
    assert list((tmp_path / "output" / "clips").glob("*.mp4"))


@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_benchmark_cli_end_to_end_with_fake_engine(tmp_path, monkeypatch, capsys):
    cfg_path = _temp_config(tmp_path)
    videos_dir = tmp_path / "videos"
    make_color_video(videos_dir / "white.mp4", [("white", 3.0)], audio=True)
    engine = BrightnessEngine()
    monkeypatch.setattr(benchmark_mod, "create_engine", lambda config, load=False, progress_cb=None: engine)
    rc = main([
        "benchmark", "--config", str(cfg_path), "--videos", str(videos_dir),
        "--duration", "1", "--sample-fps", "2", "--plain",
    ])
    out = capsys.readouterr().out
    assert rc == 0, out[-2000:]
    assert "Benchmark" in out
    bench_path = tmp_path / "output" / "reports" / "benchmark.json"
    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "benchmark"
    assert payload["settings"]["duration_limit_seconds"] == 1.0
    assert payload["settings"]["sample_fps"] == 2.0
    assert payload["videos_found"] == 1
    assert payload["per_video"][0]["sampled_frames"] == 2
    perf = payload["performance"]
    assert perf["video_realtime_factor"] is not None and perf["video_realtime_factor"] > 0
    assert perf["decode_only"]["ok"] is True and perf["decode_only"]["frames"] == 30
    assert perf["peak_memory_mb"] > 0
    assert payload["reference"]["source"] == "synthetic_non_identity_vector"
    assert payload["settings"]["images_benchmarked"] is False
    assert payload["images_found"] == 0


def test_benchmark_cli_with_images_dir(tmp_path, monkeypatch, capsys):
    cfg_path = _temp_config(tmp_path)
    videos_dir = tmp_path / "videos"
    images_dir = tmp_path / "images"
    make_color_video(videos_dir / "white.mp4", [("white", 1.0)], audio=False)
    save_solid_image(images_dir / "a.jpg", (320, 240), (255, 255, 255))
    save_solid_image(images_dir / "b.jpg", (320, 240), (0, 0, 0))
    engine = BrightnessEngine()
    monkeypatch.setattr(benchmark_mod, "create_engine", lambda config, load=False, progress_cb=None: engine)
    rc = main([
        "benchmark", "--config", str(cfg_path), "--videos", str(videos_dir),
        "--images", str(images_dir), "--duration", "1", "--plain",
    ])
    out = capsys.readouterr().out
    assert rc == 0, out[-2000:]
    payload = json.loads((tmp_path / "output" / "reports" / "benchmark.json").read_text(encoding="utf-8"))
    assert payload["settings"]["images_benchmarked"] is True
    assert payload["images_found"] == 2
    perf = payload["performance"]
    assert perf["image_avg_processing_seconds"] is not None and perf["image_avg_processing_seconds"] > 0
    assert perf["images_per_second"] is not None and perf["images_per_second"] > 0
    assert payload["image_stats"]["images_processed"] == 2
    assert payload["face_size_distribution"]["total_faces"] >= 1
