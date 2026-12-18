"""Static report generation: index.html, results.json, results.csv, observations.json."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from .report_template import REPORT_HTML_TEMPLATE

CSV_COLUMNS = [
    "media_type",
    "file",
    "level",
    "level_label_zh",
    "similarity",
    "avg_similarity",
    "faces_detected",
    "start_seconds",
    "end_seconds",
    "duration_seconds",
    "hit_count",
    "best_timestamp_seconds",
    "image_width",
    "image_height",
    "bbox",
    "face_width",
    "face_height",
    "det_score",
    "blur_laplacian",
    "processing_seconds",
    "thumbnail",
    "preview",
    "screenshot",
    "clip",
]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    _atomic_write_text(p, json.dumps(payload, ensure_ascii=False, indent=2))
    return p


def _fmt(value: Any, digits: int | None = None) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and digits is not None:
        return round(value, digits)
    return value


def _bbox_text(bbox: Any) -> str:
    if not bbox:
        return ""
    try:
        return ";".join(f"{float(v):.1f}" for v in bbox)
    except (TypeError, ValueError):
        return ""


def csv_rows(images: list[dict[str, Any]], videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten image hits and video segments into CSV rows (one row per item)."""
    rows: list[dict[str, Any]] = []
    for hit in images:
        rows.append({
            "media_type": "image",
            "file": hit.get("file"),
            "level": hit.get("level"),
            "level_label_zh": hit.get("level_label_zh"),
            "similarity": _fmt(hit.get("similarity"), 6),
            "avg_similarity": "",
            "faces_detected": hit.get("faces_detected"),
            "start_seconds": "",
            "end_seconds": "",
            "duration_seconds": "",
            "hit_count": "",
            "best_timestamp_seconds": "",
            "image_width": hit.get("width"),
            "image_height": hit.get("height"),
            "bbox": _bbox_text(hit.get("bbox")),
            "face_width": hit.get("face_width"),
            "face_height": hit.get("face_height"),
            "det_score": _fmt(hit.get("det_score"), 5),
            "blur_laplacian": _fmt(hit.get("blur_laplacian"), 3),
            "processing_seconds": _fmt(hit.get("processing_seconds"), 4),
            "thumbnail": hit.get("thumbnail") or "",
            "preview": hit.get("preview") or "",
            "screenshot": "",
            "clip": "",
        })
    for video in videos:
        probe = video.get("probe") or {}
        for seg in video.get("segments") or []:
            best = seg.get("best") or {}
            clip = seg.get("clip") or {}
            rows.append({
                "media_type": "video",
                "file": video.get("file"),
                "level": seg.get("level"),
                "level_label_zh": seg.get("level_label_zh"),
                "similarity": _fmt(seg.get("max_similarity"), 6),
                "avg_similarity": _fmt(seg.get("avg_similarity"), 6),
                "faces_detected": "",
                "start_seconds": _fmt(seg.get("start_seconds"), 3),
                "end_seconds": _fmt(seg.get("end_seconds"), 3),
                "duration_seconds": _fmt(seg.get("duration_seconds"), 3),
                "hit_count": seg.get("hit_count"),
                "best_timestamp_seconds": _fmt(best.get("timestamp"), 3),
                "image_width": probe.get("width"),
                "image_height": probe.get("height"),
                "bbox": _bbox_text(best.get("bbox")),
                "face_width": best.get("face_width"),
                "face_height": best.get("face_height"),
                "det_score": _fmt(best.get("det_score"), 5),
                "blur_laplacian": _fmt(best.get("blur_laplacian"), 3),
                "processing_seconds": "",
                "thumbnail": seg.get("thumbnail") or "",
                "preview": "",
                "screenshot": seg.get("screenshot") or "",
                "clip": clip.get("file") or "",
            })
    return rows


def write_results_csv(path: str | Path, images: list[dict[str, Any]], videos: list[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = csv_rows(images, videos)
    tmp = p.with_name(p.name + ".tmp")
    # utf-8-sig so Excel opens Chinese file names correctly.
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, p)
    return len(rows)


def render_html(report_data: dict[str, Any]) -> str:
    payload = json.dumps(report_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return REPORT_HTML_TEMPLATE.replace("__REPORT_JSON__", payload)


def write_reports(
    data: dict[str, Any],
    output_dir: str | Path,
    *,
    write_html: bool = True,
) -> dict[str, str]:
    """Write all report artefacts. ``data`` is built by ``facereel.pipeline``.

    Returns a mapping of artefact name -> path string.
    """
    out = Path(output_dir)
    reports_dir = out / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_at = data.get("generated_at") or now_iso()
    data["generated_at"] = generated_at
    images = data.get("images", [])
    videos = data.get("videos", [])
    written: dict[str, str] = {}

    run = data.get("run", {})
    results_payload = {
        "schema_version": 1,
        "generated_at": generated_at,
        "run": run,
        "stats": data.get("stats", {}),
        "images": images,
        "videos": videos,
        "errors": data.get("errors", []),
        "quality": data.get("quality", {}),
        "performance": data.get("performance", {}),
        "observations_file": "observations.json",
    }
    written["results_json"] = str(write_json(reports_dir / "results.json", results_payload))

    observations = data.get("observations") or {"images": [], "videos": []}
    observations_payload = {
        "schema_version": 1,
        "generated_at": generated_at,
        "run": {
            "engine": run.get("engine"),
            "reference": run.get("reference_summary"),
            "thresholds": run.get("thresholds"),
            "settings": run.get("settings"),
        },
        "images": observations.get("images", []),
        "videos": observations.get("videos", []),
        "notes": "Per-file / per-sampled-frame observations (cosine similarities only, no embeddings or face crops). Used for offline threshold evaluation.",
    }
    written["observations_json"] = str(write_json(reports_dir / "observations.json", observations_payload))

    written["results_csv"] = str(reports_dir / "results.csv")
    write_results_csv(reports_dir / "results.csv", images, videos)

    benchmark_payload = data.get("benchmark")
    if benchmark_payload is not None:
        written["benchmark_json"] = str(write_json(reports_dir / "benchmark.json", benchmark_payload))

    if write_html:
        html = render_html(data)
        html_path = reports_dir / "index.html"
        _atomic_write_text(html_path, html)
        written["report_html"] = str(html_path)
    return written


def clean_outputs(output_dir: str | Path, *, confirm: bool = False) -> list[str]:
    """Delete generated artefacts under ``output_dir`` only. Never touches input data.

    Removes output/{images,videos,clips,thumbnails,reports,cache} contents and any
    stray generated files directly under output_dir, keeping ``.gitkeep``.
    """
    import shutil

    out = Path(output_dir).resolve()
    if not confirm:
        raise ValueError("clean_outputs requires confirm=True")
    removed: list[str] = []
    if not out.exists():
        return removed
    # Safety guard: only directories created/written by FaceReel carry this marker.
    # This prevents `clean --output <some data dir>` from deleting unrelated media.
    if not (out / ".facereel_output").is_file():
        raise ValueError(
            f"拒绝清理: {out} 缺少 FaceReel 输出标记 (.facereel_output)。"
            "请只对 FaceReel 生成的 output 目录执行清理。"
        )
    managed_dirs = ["images", "videos", "clips", "thumbnails", "reports", "cache"]
    for name in managed_dirs:
        d = out / name
        if d.is_dir():
            for child in d.iterdir():
                if child.name == ".gitkeep":
                    continue
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
                removed.append(str(child))
        d.mkdir(parents=True, exist_ok=True)
    for child in out.iterdir():
        if child.name in {".gitkeep", ".facereel_output"} or child.name in managed_dirs:
            continue
        if child.is_file() and child.suffix in {".json", ".csv", ".html", ".tmp"}:
            child.unlink(missing_ok=True)
            removed.append(str(child))
    return removed
