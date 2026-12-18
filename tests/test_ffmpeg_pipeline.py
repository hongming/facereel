"""Integration tests for the real FFmpeg sampling / clip export pipeline.

All media is synthetic (solid-colour clips generated with local FFmpeg); a fake
brightness-driven engine supplies deterministic "faces" so no real people are used.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from facereel import benchmark as benchmark_mod
from facereel.clip_exporter import export_clip
from facereel.config import load_config
from facereel.errors import FFmpegMissingError, MediaDecodeError
from facereel.face_engine import AnalysisTimings, normalize_vector
from facereel.ffmpeg_utils import ffmpeg_status, find_ffmpeg, find_ffprobe
from facereel.matcher import thresholds_for_model
from facereel.video_search import probe_video, sample_video_frames, search_videos
from tests.conftest import BrightnessEngine, make_color_video, sha256_file

pytestmark = pytest.mark.ffmpeg

if not ffmpeg_status()["available"]:
    pytest.skip("ffmpeg/ffprobe not installed", allow_module_level=True)


@pytest.fixture
def vsetup(tmp_path):
    cfg = load_config(None, base_dir=tmp_path)
    th = thresholds_for_model(cfg, "insightface_buffalo_l")
    engine = BrightnessEngine()
    engine.load()
    template = SimpleNamespace(
        vector=normalize_vector([1.0, 0.0, 0.0, 0.0]),
        engine_backend="insightface", model_key="insightface_buffalo_l", embedding_dim=4,
    )
    return SimpleNamespace(tmp=tmp_path, cfg=cfg, th=th, engine=engine, template=template,
                           out=tmp_path / "output", ffmpeg=find_ffmpeg(), ffprobe=find_ffprobe())


def _ffprobe_json(path: Path) -> dict:
    proc = subprocess.run(
        [find_ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_probe_and_real_timestamp_sampling(vsetup):
    video = make_color_video(vsetup.tmp / "videos" / "sample.mp4", [("black", 1.0), ("white", 1.5), ("black", 1.5)], audio=True)
    probe = probe_video(video, ffprobe_bin=vsetup.ffprobe)
    assert probe.width == 320 and probe.height == 240
    assert probe.rotation == 0
    assert probe.audio_present is True
    assert probe.codec == "h264"
    assert probe.duration_seconds == pytest.approx(4.0, abs=0.25)
    assert probe.fps == pytest.approx(30.0, abs=0.5)
    assert probe.is_vfr is False

    frames = list(sample_video_frames(video, 2.0, ffmpeg_bin=vsetup.ffmpeg))
    stamps = [round(ts, 3) for _, ts, _, _ in frames]
    assert len(frames) == 8
    assert stamps == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], abs=0.04)
    assert all(img.shape == (240, 320, 3) and img.dtype == np.uint8 for _, _, img, _ in frames)
    assert all(wait >= 0.0 for *_, wait in frames)
    # t=1.5 is inside the white segment; t=0.5 is black.
    assert frames[3][2].mean() > 180 and frames[1][2].mean() < 60

    one_fps = list(sample_video_frames(video, 1.0, ffmpeg_bin=vsetup.ffmpeg))
    assert [round(ts, 2) for _, ts, _, _ in one_fps] == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=0.05)

    limited = list(sample_video_frames(video, 2.0, max_seconds=2.0, ffmpeg_bin=vsetup.ffmpeg))
    assert len(limited) == 4
    assert all(ts < 2.0 for _, ts, _, _ in limited)


def test_rotation_metadata_is_applied(vsetup):
    base = make_color_video(vsetup.tmp / "base.mp4", [("white", 2.0)])
    rot = vsetup.tmp / "rotated.mov"
    subprocess.run(
        [vsetup.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-display_rotation", "90", "-i", str(base), "-c", "copy", str(rot)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    probe = probe_video(rot, ffprobe_bin=vsetup.ffprobe)
    assert abs(probe.rotation) == 90
    assert (probe.coded_width, probe.coded_height) == (320, 240)
    assert (probe.width, probe.height) == (240, 320)  # display orientation after rotation

    frames = list(sample_video_frames(rot, 2.0, ffmpeg_bin=vsetup.ffmpeg))
    assert len(frames) == 4
    for _, ts, img, _ in frames:
        assert img.shape == (320, 240, 3), "decoded frames must be upright"
        assert img.mean() > 180


def test_vfr_video_uses_real_frame_timestamps(vsetup):
    vfr = vsetup.tmp / "vfr.mp4"
    # First 30 frames at 30 fps, remaining 50 frames at 10 fps -> genuine VFR timestamps.
    # Generated directly from a lavfi source (re-encoding a CFR intermediate shifts the PTS
    # back onto a uniform grid in this FFmpeg build).
    subprocess.run([
        vsetup.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=white:s=320x240:r=30:d=3",
        "-vf", "setpts='if(lt(N,30),N/30/TB,1+(N-30)/10/TB)'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p", str(vfr),
    ], check=True, capture_output=True, text=True, timeout=120)
    probe = probe_video(vfr, ffprobe_bin=vsetup.ffprobe)
    assert probe.is_vfr is True
    assert probe.nb_frames == 80
    assert probe.duration_seconds == pytest.approx(5.97, abs=0.2)

    pts_proc = subprocess.run(
        [vsetup.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(vfr)],
        capture_output=True, text=True, timeout=30,
    )
    real_pts = [float(x.strip().rstrip(",")) for x in pts_proc.stdout.split() if x.strip().rstrip(",")]
    assert len(real_pts) == 80
    first_pts = real_pts[0]

    frames = list(sample_video_frames(vfr, 2.0, ffmpeg_bin=vsetup.ffmpeg))
    assert len(frames) >= 9
    stamps = [ts for _, ts, _, _ in frames]
    diffs = [b - a for a, b in zip(stamps, stamps[1:])]
    assert stamps[0] == pytest.approx(0.0, abs=0.01)
    assert all(0.49 <= d <= 0.65 for d in diffs), diffs
    # Every reported timestamp is an actual source frame PTS (within rounding),
    # and spacing is NOT the synthetic uniform 0.5s grid.
    for ts in stamps:
        target = first_pts + ts
        assert min(abs(target - p) for p in real_pts) < 0.01, f"{ts} is not a real frame timestamp"
    assert any(abs(d - 0.5) > 0.005 for d in diffs), "VFR timestamps should not collapse to uniform 0.5s grid"


def test_search_videos_merges_hits_saves_one_best_screenshot_per_segment(vsetup):
    vdir = vsetup.tmp / "videos"
    video = make_color_video(
        vdir / "活动 片段.mp4",
        [("black", 2.0), ("white", 2.0), ("black", 4.0), ("gray", 2.0)],
        audio=True,
    )
    before = sha256_file(video)
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2, merge_gap_seconds=2.0, minimum_hits=2, export_clips=False,
    )
    assert res.total_files == 1
    assert res.errors == []
    assert res.stats["sampled_frames"] == 20
    assert res.stats["frames_with_faces"] == 8
    assert res.stats["faces_detected"] == 8
    assert res.stats["hit_frames"] == 8
    assert res.stats["segments_total"] == 2
    assert res.stats["segments_strong"] == 1 and res.stats["segments_review"] == 1
    assert res.stats["videos_with_segments"] == 1
    assert res.stats["clips_exported"] == 0
    assert res.stats["realtime_factor"] is not None and res.stats["realtime_factor"] > 0
    assert res.stats["detect_seconds"] > 0 and res.stats["decode_wait_seconds"] >= 0

    assert len(res.matched_videos) == 1
    v = res.matched_videos[0]
    assert v["file"] == "活动 片段.mp4"
    p = v["probe"]
    assert p["audio_present"] is True and p["duration_seconds"] == pytest.approx(10.0, abs=0.25)
    assert p["width"] == 320 and p["height"] == 240
    segs = v["segments"]
    assert len(segs) == 2

    s1, s2 = segs
    assert s1["index"] == 1 and s1["level"] == "strong" and s1["review_reason"] is None
    assert s1["start_seconds"] == pytest.approx(2.0, abs=0.05)
    assert s1["end_seconds"] == pytest.approx(3.5, abs=0.05)
    assert s1["duration_seconds"] == pytest.approx(1.5, abs=0.05)
    assert s1["hit_count"] == 4
    assert s1["max_similarity"] == pytest.approx(0.90, abs=1e-4)
    assert s1["avg_similarity"] == pytest.approx(0.90, abs=1e-4)
    assert s1["best"]["similarity"] == pytest.approx(0.90, abs=1e-4)
    assert s1["best"]["face_width"] == 100 and s1["best"]["face_height"] == 120
    assert s1["screenshot"] == "videos/vid_0001_seg_01.jpg"
    assert s1["thumbnail"] == "thumbnails/videos/vid_0001_seg_01.jpg"
    assert (vsetup.out / s1["screenshot"]).is_file()
    assert (vsetup.out / s1["thumbnail"]).is_file()
    assert s1["clip"] is None

    assert s2["index"] == 2 and s2["level"] == "review" and s2["review_reason"] is None
    assert s2["start_seconds"] == pytest.approx(8.0, abs=0.05)
    assert s2["end_seconds"] == pytest.approx(9.5, abs=0.05)
    assert s2["hit_count"] == 4
    assert s2["max_similarity"] == pytest.approx(0.43, abs=1e-4)
    assert (vsetup.out / s2["screenshot"]).is_file()
    # With the default 3s padding the two padded ranges overlap ([0,6.5] and [5,10])
    # and are planned as ONE merged clip range; nothing is exported because export_clips=False.
    assert len(v["clip_ranges"]) == 1
    rng = v["clip_ranges"][0]
    assert rng["segment_indices"] == [1, 2] and rng["file"] is None and rng["error"] is None
    assert rng["start_seconds"] == 0.0 and rng["end_seconds"] == pytest.approx(10.0, abs=0.25)

    # Exactly one screenshot + thumbnail per segment (no flooding from repeated hits).
    assert len(list((vsetup.out / "videos").glob("*.jpg"))) == 2
    assert len(list((vsetup.out / "thumbnails" / "videos").glob("*.jpg"))) == 2
    assert not list((vsetup.out / "clips").glob("*"))
    assert sha256_file(video) == before

    # Observations power offline threshold comparison.
    assert len(res.observations) == 1
    frames = res.observations[0]["frames"]
    assert len(frames) == 20
    assert [round(f["timestamp"], 2) for f in frames[:5]] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0], abs=0.02)
    assert frames[0]["best"] is None and frames[4]["best"]["similarity"] == pytest.approx(0.90, abs=1e-4)
    assert frames[16]["best"]["similarity"] == pytest.approx(0.43, abs=1e-4)
    assert res.observations[0]["error"] is None


def test_export_clips_keeps_audio_and_merges_overlapping_padded_ranges(vsetup):
    vdir = vsetup.tmp / "videos"
    # Hits: white 1.0-2.0s (2 hits) and 4.5-6.0s (3 hits); gap 3.0s > merge_gap 2.0s -> 2 segments.
    # Padded ranges [0,4.5] and [1.5,8.0] overlap -> one merged exported clip.
    video = make_color_video(
        vdir / "merged 片段.mp4",
        [("black", 1.0), ("white", 1.0), ("black", 2.5), ("white", 1.5), ("black", 2.0)],
        audio=True,
    )
    before = sha256_file(video)
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2, merge_gap_seconds=2.0, minimum_hits=2,
        export_clips=True, clip_padding_before=3.0, clip_padding_after=3.0,
    )
    assert res.errors == []
    assert res.stats["clips_exported"] == 1
    v = res.matched_videos[0]
    segs = v["segments"]
    assert len(segs) == 2
    assert segs[0]["start_seconds"] == pytest.approx(1.0, abs=0.05)
    assert segs[0]["end_seconds"] == pytest.approx(1.5, abs=0.05)
    assert segs[1]["start_seconds"] == pytest.approx(4.5, abs=0.05)
    assert segs[1]["end_seconds"] == pytest.approx(5.5, abs=0.05)

    ranges = v["clip_ranges"]
    assert len(ranges) == 1
    r = ranges[0]
    assert r["segment_indices"] == [1, 2]
    assert r["start_seconds"] == 0.0
    assert r["end_seconds"] == pytest.approx(8.0, abs=0.2)
    assert r["file"] and r["file"].startswith("clips/") and r["file"].endswith("_clip_01.mp4")
    assert r["error"] is None
    # Both segments point to the same merged clip with their own source spans.
    for seg in segs:
        assert seg["clip"]["file"] == r["file"]
        assert seg["clip"]["merged_segments"] == [1, 2]
        assert seg["clip"]["clip_start_seconds"] == 0.0
    assert segs[0]["clip"]["source_start_seconds"] != segs[1]["clip"]["source_start_seconds"]

    clips = list((vsetup.out / "clips").glob("*.mp4"))
    assert len(clips) == 1 and clips[0].name == Path(r["file"]).name
    assert clips[0].stat().st_size > 5000
    meta = _ffprobe_json(clips[0])
    vstreams = [s for s in meta["streams"] if s["codec_type"] == "video"]
    astreams = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    assert len(vstreams) == 1 and vstreams[0]["codec_name"] == "h264"
    assert (vstreams[0]["width"], vstreams[0]["height"]) == (320, 240)
    assert len(astreams) == 1 and astreams[0]["codec_name"] == "aac"  # audio preserved
    assert float(meta["format"]["duration"]) == pytest.approx(8.0, abs=0.35)
    assert sha256_file(video) == before, "source video must never be modified"
    # No leftover .part files.
    assert not list((vsetup.out / "clips").glob("*.part*"))


def test_export_clip_silent_video(vsetup):
    vdir = vsetup.tmp / "videos"
    video = make_color_video(vdir / "silent.mp4", [("black", 1.0), ("white", 2.0), ("black", 1.0)], audio=False)
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2, merge_gap_seconds=2.0, minimum_hits=2,
        export_clips=True, clip_padding_before=1.0, clip_padding_after=1.0,
    )
    assert res.errors == []
    v = res.matched_videos[0]
    assert len(v["segments"]) == 1
    seg = v["segments"][0]
    assert seg["hit_count"] == 4 and seg["level"] == "strong"
    assert seg["start_seconds"] == pytest.approx(1.0, abs=0.05) and seg["end_seconds"] == pytest.approx(2.5, abs=0.05)
    r = v["clip_ranges"][0]
    assert r["start_seconds"] == pytest.approx(0.0, abs=0.05) and r["end_seconds"] == pytest.approx(3.5, abs=0.1)
    clip = vsetup.out / r["file"]
    assert clip.is_file()
    meta = _ffprobe_json(clip)
    assert [s["codec_name"] for s in meta["streams"] if s["codec_type"] == "video"] == ["h264"]
    assert [s for s in meta["streams"] if s["codec_type"] == "audio"] == []
    assert float(meta["format"]["duration"]) == pytest.approx(3.5, abs=0.35)


def test_single_hit_video_is_review_and_not_dropped(vsetup):
    vdir = vsetup.tmp / "videos"
    # A short white island (0.9-1.1s) covers exactly one 2 fps sample (t=1.0s).
    make_color_video(vdir / "flash.mp4", [("black", 0.9), ("white", 0.2), ("black", 2.0)], fps=30)
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2, merge_gap_seconds=2.0, minimum_hits=2,
        export_clips=False,
    )
    assert res.errors == []
    segs = res.matched_videos[0]["segments"]
    assert len(segs) == 1
    seg = segs[0]
    assert seg["hit_count"] == 1
    assert seg["level"] == "review" and seg["review_reason"] == "single_frame_hit"
    assert seg["max_similarity"] == pytest.approx(0.90, abs=1e-4)
    assert (vsetup.out / seg["screenshot"]).is_file()
    assert res.stats["segments_review"] == 1 and res.stats["segments_strong"] == 0


def test_no_face_video_corrupt_video_and_empty_directory(vsetup):
    vdir = vsetup.tmp / "videos"
    make_color_video(vdir / "black.mp4", [("black", 2.0)])
    (vdir / "broken.mp4").write_bytes(b"not a video")
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2,
    )
    assert res.total_files == 2
    assert len(res.errors) == 1 and res.errors[0]["file"] == "broken.mp4"
    assert res.errors[0]["stage"] == "probe"
    # The good video still processed: no faces -> no error, no segments.
    good = next(v for v in res.videos if v["file"] == "black.mp4")
    assert good["error"] is None and good["segments"] == [] and good["clip_ranges"] == []
    assert good["stats"]["sampled_frames"] == 4 and good["stats"]["faces_detected"] == 0
    obs_good = next(o for o in res.observations if o["file"] == "black.mp4")
    assert len(obs_good["frames"]) == 4 and all(f["best"] is None for f in obs_good["frames"])
    assert res.matched_videos == []
    assert res.stats["videos_processed"] == 1 and res.stats["videos_failed"] == 1
    assert not list((vsetup.out / "videos").glob("*.jpg"))

    empty = vsetup.tmp / "empty_videos"
    empty.mkdir()
    res_empty = search_videos(empty, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg, output_dir=vsetup.out)
    assert res_empty.total_files == 0 and res_empty.errors == [] and res_empty.matched_videos == []
    assert res_empty.stats["sampled_frames"] == 0 and res_empty.stats["realtime_factor"] is None

    with pytest.raises(MediaDecodeError):
        list(sample_video_frames(vdir / "broken.mp4", 2.0, ffmpeg_bin=vsetup.ffmpeg))


def test_max_seconds_limit_benchmark_building_block(vsetup):
    vdir = vsetup.tmp / "videos"
    make_color_video(vdir / "white.mp4", [("white", 5.0)], audio=True)
    res = search_videos(
        vdir, vsetup.engine, vsetup.template, vsetup.th, vsetup.cfg,
        output_dir=vsetup.out, sample_fps=2, max_seconds_per_video=2.0,
        write_assets=False, build_segments=False,
    )
    assert res.errors == []
    obs = res.observations[0]
    assert len(obs["frames"]) == 4
    assert all(f["timestamp"] < 2.0 for f in obs["frames"])
    st = res.videos[0]["stats"]
    assert st["processed_seconds"] == pytest.approx(2.0, abs=1e-6)
    assert st["sampled_frames"] == 4
    assert res.stats["video_seconds_processed"] == pytest.approx(2.0, abs=1e-6)
    assert res.stats["realtime_factor"] is not None and res.stats["realtime_factor"] > 0
    assert res.videos[0]["segments"] == []
    assert not list((vsetup.out / "videos").glob("*.jpg"))


def test_run_benchmark_measures_real_pipeline(vsetup, monkeypatch):
    vdir = vsetup.tmp / "videos"
    make_color_video(vdir / "white.mp4", [("white", 5.0)], audio=True)
    engine = BrightnessEngine()
    monkeypatch.setattr(benchmark_mod, "create_engine", lambda config, load=False, progress_cb=None: engine)
    payload = benchmark_mod.run_benchmark(
        vdir, vsetup.cfg, duration=2.0, sample_fps=2.0, output_dir=vsetup.out,
    )
    assert payload["mode"] == "benchmark"
    assert payload["reference"]["source"] == "synthetic_non_identity_vector"
    assert payload["settings"]["duration_limit_seconds"] == 2.0
    assert payload["settings"]["sample_fps"] == 2.0
    perf = payload["performance"]
    assert perf["model_load_seconds"] == pytest.approx(0.01, abs=1e-6)
    assert perf["video_realtime_factor"] is not None and perf["video_realtime_factor"] > 0
    assert perf["video_seconds_processed"] == pytest.approx(2.0, abs=1e-6)
    assert perf["sampled_frames"] == 4
    assert perf["detect_seconds"] > 0 and perf["extract_seconds"] > 0
    assert perf["peak_memory_mb"] and perf["peak_memory_mb"] > 0
    assert perf["decode_wait_seconds"] is not None
    dec = perf["decode_only"]
    assert dec is not None and dec["decode_seconds"] > 0 and dec["frames"] == 60
    assert dec["media_seconds"] == pytest.approx(2.0, abs=1e-6)
    assert dec["realtime_factor"] is not None and dec["realtime_factor"] > 0
    assert len(payload["per_video"]) == 1
    pv = payload["per_video"][0]
    assert pv["file"] == "white.mp4" and pv["sampled_frames"] == 4
    assert pv["processed_seconds"] == pytest.approx(2.0, abs=1e-6)
    assert payload["input_resolutions"]["videos"] == [{"width": 320, "height": 240, "count": 1}]
    buckets = {b["label"]: b["count"] for b in payload["face_size_distribution"]["buckets"]}
    assert buckets["80-111px"] == 4  # one 100px-wide synthetic face in each of 4 sampled frames
    assert payload["errors"] == []
    assert payload["environment"]["packages"]["numpy"]
    assert payload["videos_found"] == 1

    empty = vsetup.tmp / "empty_videos"
    empty.mkdir()
    empty_payload = benchmark_mod.run_benchmark(empty, vsetup.cfg, duration=2.0, output_dir=vsetup.out)
    assert empty_payload["videos_found"] == 0 and empty_payload["per_video"] == []
    assert empty_payload["performance"]["video_realtime_factor"] is None


def test_clip_exporter_error_handling(vsetup, tmp_path):
    bad_range = export_clip(tmp_path / "missing.mp4", tmp_path / "out.mp4", 5.0, 4.0, ffmpeg_bin=vsetup.ffmpeg)
    assert bad_range["ok"] is False and "无效" in bad_range["error"]
    missing = export_clip(tmp_path / "missing.mp4", tmp_path / "out.mp4", 0.0, 1.0, ffmpeg_bin=vsetup.ffmpeg)
    assert missing["ok"] is False
    assert not (tmp_path / "out.mp4").exists()
