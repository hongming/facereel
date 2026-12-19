"""Local media helpers: decoding (EXIF / HEIC aware), annotation and paths."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import InputDirectoryError, MediaDecodeError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}

# High-resolution phone photos (48MP) are well below this. It is raised slightly
# above Pillow's default to be tolerant of large event photos while still
# guarding against decompression bombs.
MAX_IMAGE_PIXELS = 250_000_000

LEVEL_COLORS_BGR = {
    "strong": (88, 209, 48),   # #30D158
    "review": (10, 159, 255),  # #FF9F0A
    "no_match": (142, 142, 147),
}
LEVEL_TEXT = {"strong": "Strong Candidate", "review": "Review", "no_match": "No Match"}
LEVEL_TEXT_ZH = {"strong": "高相似度候选", "review": "待人工复核", "no_match": "未匹配"}

_HEIC_REGISTERED = False
_HEIC_AVAILABLE = False


def init_heic_support() -> bool:
    """Register the HEIC/HEIF opener with Pillow once. Returns availability."""
    global _HEIC_REGISTERED, _HEIC_AVAILABLE
    if _HEIC_REGISTERED:
        return _HEIC_AVAILABLE
    _HEIC_REGISTERED = True
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
        _HEIC_AVAILABLE = True
    except Exception:  # pragma: no cover - depends on optional native wheel
        _HEIC_AVAILABLE = False
    return _HEIC_AVAILABLE


def heic_available() -> bool:
    return init_heic_support()


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image as an upright BGR uint8 array.

    EXIF orientation is applied via ``ImageOps.exif_transpose``. HEIC/HEIF is
    supported when ``pillow-heif`` is installed. The original file is only read.
    """
    p = Path(path)
    init_heic_support()
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                if im.mode in ("RGBA", "LA", "P"):
                    # Composite transparent PNGs over white instead of black.
                    rgba = im.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    im = Image.alpha_composite(background, rgba).convert("RGB")
                else:
                    im = im.convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise MediaDecodeError("图像像素数据为空或格式异常")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except MediaDecodeError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        hint = ""
        if p.suffix.lower() in {".heic", ".heif"} and not _HEIC_AVAILABLE:
            hint = "（HEIC 解码组件 pillow-heif 不可用）"
        raise MediaDecodeError(f"无法解码图片{hint}: {type(exc).__name__}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - decoder plugins raise varied errors
        raise MediaDecodeError(f"无法解码图片: {type(exc).__name__}: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


def save_jpeg(path: str | Path, image_bgr: np.ndarray, quality: int = 90) -> None:
    """Write a JPEG (atomic replace, Unicode-path safe)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise MediaDecodeError(f"无法编码预览图: {p}")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, p)


def scan_media(root: str | Path, kind: str) -> list[Path]:
    """Recursively list supported images or videos, sorted deterministically."""
    base = Path(root)
    if not base.exists() or not base.is_dir():
        raise InputDirectoryError(f"目录不存在或不是文件夹: {base}")
    extensions = IMAGE_EXTENSIONS if kind == "images" else VIDEO_EXTENSIONS
    if kind not in {"images", "videos"}:
        raise ValueError(f"unknown media kind: {kind}")
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        # Skip hidden directories and macOS resource-fork directories.
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in filenames:
            if name.startswith(".") or name.startswith("._"):
                continue
            p = Path(dirpath) / name
            if p.suffix.lower() in extensions and p.is_file():
                files.append(p)
    files.sort(key=lambda p: p.relative_to(base).as_posix().lower())
    return files


def resize_max_dimension(image_bgr: np.ndarray, max_dimension: int) -> np.ndarray:
    """Downscale so the longest side is at most ``max_dimension`` (never upscale)."""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dimension:
        return image_bgr
    scale = max_dimension / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def annotate_face(
    image_bgr: np.ndarray,
    bbox: Iterable[float],
    label: str,
    level: str,
    *,
    label_top_margin: int = 0,
) -> np.ndarray:
    """Draw one target face box + label on a copy of the image. Other faces untouched.

    ``label_top_margin`` keeps the label below a fixed top strip (the live HUD)
    when the face box reaches the top edge of the frame.
    """
    img = image_bgr.copy()
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1i = max(0, min(w - 1, int(round(x1))))
    y1i = max(0, min(h - 1, int(round(y1))))
    x2i = max(0, min(w - 1, int(round(x2))))
    y2i = max(0, min(h - 1, int(round(y2))))
    color = LEVEL_COLORS_BGR.get(level, LEVEL_COLORS_BGR["review"])
    short_side = min(h, w)
    thickness = max(2, min(8, int(round(short_side / 360))))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(1.5, short_side / 820.0))
    text_thickness = max(1, thickness - 1)
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
    pad = max(4, int(round(6 * font_scale)))
    box_h = th + baseline + 2 * pad
    # Label above the face box when there is room, otherwise just inside the top
    # (but never under ``label_top_margin``, e.g. a live HUD bar).
    lx1 = max(0, min(w - (tw + 2 * pad), x1i))
    margin = max(0, int(label_top_margin))
    preferred_above = y1i - box_h - 3
    if preferred_above >= margin:
        ly1 = preferred_above
    else:
        ly1 = min(max(margin, y1i + 3), max(margin, h - box_h))
    ly2 = min(h, ly1 + box_h)
    cv2.rectangle(img, (lx1, ly1), (min(w - 1, lx1 + tw + 2 * pad), ly2), color, -1)
    cv2.putText(
        img, label, (lx1 + pad, ly2 - baseline - pad),
        font, font_scale, (12, 12, 12), text_thickness, cv2.LINE_AA,
    )
    cv2.rectangle(img, (x1i, y1i), (x2i, y2i), color, thickness, cv2.LINE_AA)
    return img


def crop_thumbnail_around_face(
    image_bgr: np.ndarray,
    bbox: Iterable[float],
    target_width: int = 640,
    aspect: float = 4.0 / 3.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Crop a context window around one face and resize to ``target_width``.

    Returns ``(thumbnail, bbox_in_thumbnail_coordinates)``. Only the target face
    is cropped/zoomed; no other-face crops are produced anywhere in FaceReel.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    fw, fh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # Include roughly the head and shoulders: 1.75x face width each side.
    half_w = max(fw * 1.75, fh * 1.35 * aspect, 48.0)
    half_h = half_w / aspect
    if half_w * 2 > w:
        half_w = w / 2.0
        half_h = half_w / aspect
    if half_h * 2 > h:
        half_h = h / 2.0
        half_w = half_h * aspect
    crop_w = max(1, int(round(half_w * 2)))
    crop_h = max(1, int(round(half_h * 2)))
    # Shift the window gently upward so the face sits slightly below center.
    cy = cy - (fh * 0.08)
    left = int(round(cx - crop_w / 2.0))
    top = int(round(cy - crop_h / 2.0))
    left = max(0, min(w - crop_w, left))
    top = max(0, min(h - crop_h, top))
    crop = image_bgr[top:top + crop_h, left:left + crop_w]
    out_h = max(1, int(round(target_width / aspect)))
    thumb = cv2.resize(crop, (target_width, out_h), interpolation=cv2.INTER_AREA)
    sx, sy = target_width / float(crop_w), out_h / float(crop_h)
    mapped = ((x1 - left) * sx, (y1 - top) * sy, (x2 - left) * sx, (y2 - top) * sy)
    return thumb, mapped


def safe_slug(text: str, max_ascii: int = 20) -> str:
    """ASCII-safe slug + short stable hash, suitable for generated file names."""
    digest = hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:8]
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    cleaned = cleaned[:max_ascii].strip("_")
    return f"{cleaned}_{digest}" if cleaned else digest


def relative_url(target: str | Path, start_dir: str | Path) -> str:
    """Relative URL from a report directory to a file, quoting each path segment."""
    rel = os.path.relpath(str(target), str(start_dir)).replace(os.sep, "/")
    if rel.startswith("./"):
        rel = rel[2:]
    return "/".join(quote(part, safe="") for part in rel.split("/"))


def format_timestamp(seconds: float, decimals: int = 1) -> str:
    """Format seconds as MM:SS.s or HH:MM:SS.s."""
    if seconds is None or seconds != seconds:  # NaN guard
        return "--:--"
    seconds = max(0.0, float(seconds))
    if seconds >= 3600:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:0{3 + decimals}.{decimals}f}"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:0{3 + decimals}.{decimals}f}"
