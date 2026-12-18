"""Model download / verification helpers aligned with InsightFace 2.2.

Official package: ``pip install insightface`` (PyPI 2.2). Its model packages are
published on the GitHub release tag ``model-zoo`` and cached under
``<root>/models/<name>/``. We keep the same URL and directory layout while using
our own timeout-controlled, resumable downloader (the upstream downloader has no
read timeout). Weights are fetched once into the project's ``models/`` directory
and are then fully usable offline. No cloud AI service is ever called.

Licence note (from the official InsightFace README): the library code is MIT,
but the pretrained models are for non-commercial research only.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable
from urllib.parse import quote

from .errors import ModelDownloadError

# Official InsightFace 2.2 model-zoo release (see insightface.utils.storage).
INSIGHTFACE_MODEL_ZOO_TAG = "model-zoo"
INSIGHTFACE_BASE_URL = (
    f"https://github.com/deepinsight/insightface/releases/download/{INSIGHTFACE_MODEL_ZOO_TAG}"
)
OPENCV_ZOO_BASE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
OPENCV_MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{OPENCV_ZOO_BASE_URL}/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{OPENCV_ZOO_BASE_URL}/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}
# Files that must exist for the primary model package to be considered complete.
# Official model-zoo/buffalo_l.zip contains: det_10g.onnx, w600k_r50.onnx,
# 1k3d68.onnx, 2d106det.onnx, genderage.onnx. FaceReel only loads detection
# (det_10g) and recognition (w600k_r50); the unused files are ignored by
# allowed_modules=["detection", "recognition"].
REQUIRED_INSIGHTFACE_FILES = {
    "buffalo_l": ("det_10g.onnx", "w600k_r50.onnx"),
}
# Official release asset digests published by the GitHub Releases API
# (GET /repos/deepinsight/insightface/releases/tags/model-zoo, field assets[].digest).
# Verified before extraction; a mismatch aborts and deletes the downloaded zip.
KNOWN_ZIP_SHA256 = {
    "buffalo_l.zip": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
}

ProgressCallback = Callable[[int, int], None]


def stderr_download_progress(label: str) -> ProgressCallback:
    """Lightweight progress printer for large one-off model downloads."""
    state = {"last": 0.0, "pct": -1, "tty": sys.stderr.isatty()}

    def cb(done: int, total: int) -> None:
        now = time.monotonic()
        if total and total > 0:
            pct = int(done * 100 / total)
            if state["tty"]:
                if now - state["last"] >= 0.5 or done >= total:
                    state["last"] = now
                    print(
                        f"\r  {label}: {pct:3d}%  {done / 1e6:6.1f}/{total / 1e6:.1f} MB",
                        end="", file=sys.stderr, flush=True,
                    )
            elif pct >= state["pct"] + 10 or done >= total:
                state["pct"] = pct
                print(f"  {label}: {pct}%  ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", file=sys.stderr, flush=True)
        elif now - state["last"] >= 1.0:
            state["last"] = now
            print(f"\r  {label}: {done / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)

    return cb


def _newline_if_tty() -> None:
    if sys.stderr.isatty():
        print(file=sys.stderr)


PARALLEL_DOWNLOAD_THRESHOLD = 16 * 1024 * 1024  # 16 MiB
PARALLEL_CHUNK_SIZE = 8 * 1024 * 1024            # 8 MiB per ranged request
PARALLEL_WORKERS = 24
DEFAULT_TIMEOUT = (20.0, 40.0)                   # connect / per-read seconds
_USER_AGENT = "FaceReel/0.1 (local model download)"

_GITHUB_RELEASE_RE = re.compile(
    r"^https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/([^/]+)$"
)
_RELEASE_ASSET_API_CACHE: dict[str, str | None] = {}


class _RangeUnsupported(Exception):
    """Server ignored a Range request; fall back to a single stream."""


def _github_release_asset_api_url(url: str, timeout: tuple[float, float] = (10.0, 20.0)) -> str | None:
    """Resolve an official github.com release asset URL to the GitHub REST API asset URL.

    Both endpoints belong to the same official GitHub release. Depending on the
    network, github.com can be slow or unreachable while api.github.com works
    (and vice versa), so FaceReel tries the API endpoint first and falls back to
    the canonical release URL. No third-party mirror is ever used.
    """
    if url in _RELEASE_ASSET_API_CACHE:
        return _RELEASE_ASSET_API_CACHE[url]
    m = _GITHUB_RELEASE_RE.match(url)
    if not m:
        return None
    import requests

    owner, repo, tag, filename = m.groups()
    result: str | None = None
    try:
        api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{quote(tag, safe='')}"
        resp = requests.get(
            api, timeout=timeout,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
        )
        resp.raise_for_status()
        for asset in resp.json().get("assets", []):
            if asset.get("name") == filename and isinstance(asset.get("url"), str):
                result = asset["url"]
                break
    except Exception:  # noqa: BLE001 - network/JSON errors fall back to the canonical URL
        result = None
    _RELEASE_ASSET_API_CACHE[url] = result
    return result


def _signed_url_expiry(signed_url: str) -> float:
    """Best-effort expiry (epoch seconds) parsed from GitHub's signed asset URL."""
    try:
        from urllib.parse import parse_qs, urlparse

        q = parse_qs(urlparse(signed_url).query)
        se = (q.get("se") or [""])[0]
        if se:
            return float(se)
        # Azure-style signed URLs also carry an expiry timestamp in the signature.
        st = (q.get("st") or [""])[0]
        if st:
            from datetime import datetime

            return datetime.fromisoformat(st.replace("Z", "+00:00")).timestamp() + 3600
    except Exception:  # noqa: BLE001
        pass
    return time.time() + 3000.0


def _resolve_signed_asset_url(
    api_url: str, extra_headers: dict[str, str] | None = None, timeout: tuple[float, float] = DEFAULT_TIMEOUT
) -> str | None:
    """Make ONE API call and return the redirected signed CDN URL (not the body).

    The signed URL stays valid for a while and can be used for all parallel
    Range requests, which keeps unauthenticated GitHub API usage to ~1 call.
    """
    import requests

    headers = {"User-Agent": _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    try:
        with requests.get(api_url, allow_redirects=False, stream=True, timeout=timeout, headers=headers) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")
                if location and location.startswith("https://"):
                    return location
    except Exception:  # noqa: BLE001
        return None
    return None


def _load_cached_signed_url(dest: Path, api_url: str) -> str | None:
    import json

    cache_path = dest.with_name(dest.name + ".parts") / "signed_url.json"
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("api_url") == api_url and float(data.get("expires", 0)) > time.time() + 180:
            return str(data.get("signed_url") or "") or None
    except Exception:  # noqa: BLE001
        pass
    return None


def _save_cached_signed_url(dest: Path, api_url: str, signed_url: str) -> None:
    import json

    try:
        parts_dir = dest.with_name(dest.name + ".parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        (parts_dir / "signed_url.json").write_text(
            json.dumps({"api_url": api_url, "signed_url": signed_url, "expires": _signed_url_expiry(signed_url)}),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass


def _probe_remote_size(
    url: str, timeout: tuple[float, float] = (25.0, 40.0), extra_headers: dict[str, str] | None = None
) -> tuple[int | None, bool]:
    """Return (total_size, supports_ranges) using a 1-byte ranged GET.

    A HEAD request is avoided because some release CDNs answer it slowly or not
    at all. The ranged GET is closed immediately after reading headers.
    """
    import requests

    headers = {"User-Agent": _USER_AGENT, "Range": "bytes=0-0"}
    if extra_headers:
        headers.update(extra_headers)
    try:
        with requests.get(
            url, stream=True, timeout=timeout, allow_redirects=True, headers=headers,
        ) as resp:
            if resp.status_code == 206:
                content_range = resp.headers.get("content-range", "")
                tail = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
                return (int(tail) if tail.isdigit() else None), True
            if resp.status_code == 200:
                length = resp.headers.get("content-length")
                return (int(length) if length and length.isdigit() else None), False
            return None, False
    except Exception:  # noqa: BLE001
        return None, False


def _download_parallel(
    url: str,
    dest: Path,
    total: int,
    *,
    request_url: str | None = None,
    request_headers: dict[str, str] | None = None,
    progress_cb: ProgressCallback | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
) -> Path:
    """Download a large file in parallel HTTP Range chunks, resumable across runs.

    Release CDN throughput per connection can be low; concurrent 8 MiB ranges
    give a large speed-up. Every chunk is length-checked before the final file
    is assembled and atomically renamed. ``url`` is the canonical URL recorded
    for resume identity; ``request_url``/``request_headers`` are what requests
    actually use (e.g. the GitHub API asset endpoint). Raises
    _RangeUnsupported if the server ignores Range, and other exceptions on
    network failure (partial chunks are kept for a later resume).
    """
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import requests

    dest = Path(dest)
    req_url = request_url or url
    base_headers = {"User-Agent": _USER_AGENT}
    if request_headers:
        base_headers.update(request_headers)
    chunk_size = PARALLEL_CHUNK_SIZE
    parts_dir = dest.with_name(dest.name + ".parts")
    meta_path = parts_dir / "meta.json"
    expected_ranges = [
        (i, i * chunk_size, min(total, (i + 1) * chunk_size) - 1)
        for i in range((total + chunk_size - 1) // chunk_size)
    ]
    meta = {"url": url, "total": total, "chunk_size": chunk_size, "chunks": len(expected_ranges)}
    can_resume = False
    if meta_path.is_file():
        try:
            can_resume = json.loads(meta_path.read_text(encoding="utf-8")) == meta
        except Exception:  # noqa: BLE001
            can_resume = False
    if not can_resume:
        if parts_dir.exists():
            shutil.rmtree(parts_dir)
        parts_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    lock = threading.Lock()
    have: dict[int, int] = {}
    for i, start, end in expected_ranges:
        path = parts_dir / f"chunk_{i:05d}.bin"
        size = path.stat().st_size if path.is_file() else 0
        have[i] = max(0, min(size, end - start + 1))
        if size > end - start + 1:
            path.unlink(missing_ok=True)
            have[i] = 0
    state = {"last": 0.0, "unsupported": False}

    def _report(force: bool = False) -> None:
        if not progress_cb:
            return
        now = time.monotonic()
        if not force and now - state["last"] < 0.4:
            return
        state["last"] = now
        with lock:
            done = sum(have.values())
        progress_cb(done, total)

    def _fetch_chunk(idx: int, start: int, end: int) -> None:
        target_len = end - start + 1
        path = parts_dir / f"chunk_{idx:05d}.bin"
        last_exc: Exception | None = None
        for attempt in range(1, 26):
            if state["unsupported"]:
                return
            with lock:
                current = have.get(idx, 0)
            if current >= target_len:
                return
            req_start = start + current
            try:
                req_headers = dict(base_headers)
                req_headers["Range"] = f"bytes={req_start}-{end}"
                with requests.get(
                    req_url, stream=True, timeout=timeout, allow_redirects=True,
                    headers=req_headers,
                ) as resp:
                    if resp.status_code == 200:
                        if current == 0 and req_start == start:
                            raise _RangeUnsupported("server ignored Range and returned 200")
                        # A resumed request was answered with the full resource:
                        # keep existing chunks safe and retry instead of restarting.
                        raise IOError("server ignored Range for a resumed chunk request")
                    if resp.status_code == 416:
                        # Re-check size on disk; treat as complete if it already matches.
                        on_disk = path.stat().st_size if path.is_file() else 0
                        if on_disk == target_len:
                            with lock:
                                have[idx] = target_len
                            return
                        path.unlink(missing_ok=True)
                        with lock:
                            have[idx] = 0
                        raise IOError("HTTP 416 while resuming chunk; restarting chunk")
                    resp.raise_for_status()
                    cr = resp.headers.get("content-range", "")
                    if cr.startswith("bytes "):
                        try:
                            cr_start = int(cr.split(" ", 1)[1].split("-", 1)[0])
                        except ValueError:
                            cr_start = -1
                        if cr_start != req_start:
                            raise IOError(f"unexpected Content-Range: {cr!r}")
                    written = 0
                    with open(path, "ab" if current > 0 else "wb") as fh:
                        for piece in resp.iter_content(chunk_size=256 * 1024):
                            if not piece:
                                continue
                            if current + written + len(piece) > target_len:
                                raise IOError("server returned more bytes than requested")
                            fh.write(piece)
                            written += len(piece)
                            with lock:
                                have[idx] = current + written
                            _report()
                on_disk = path.stat().st_size if path.is_file() else 0
                if on_disk != target_len:
                    raise IOError(f"chunk {idx} incomplete: {on_disk}/{target_len} bytes")
                with lock:
                    have[idx] = target_len
                return
            except _RangeUnsupported:
                state["unsupported"] = True
                return
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 25:
                    time.sleep(min(1.0 + 0.75 * attempt, 5.0))
        raise IOError(f"chunk {idx} failed after retries: {last_exc}")

    try:
        workers = min(PARALLEL_WORKERS, len(expected_ranges))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fr-dl") as pool:
            futures = [pool.submit(_fetch_chunk, i, start, end) for i, start, end in expected_ranges]
            first_error: Exception | None = None
            for fut in futures:
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    if first_error is None:
                        first_error = exc
        if state["unsupported"]:
            raise _RangeUnsupported("server does not support Range for this resource")
        if first_error is not None:
            raise first_error
        # Assemble in order and verify the total length.
        part = dest.with_name(dest.name + ".part")
        assembled = 0
        with open(part, "wb") as out:
            for i, start, end in expected_ranges:
                chunk_path = parts_dir / f"chunk_{i:05d}.bin"
                with open(chunk_path, "rb") as src:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                assembled += end - start + 1
        if assembled != total or part.stat().st_size != total:
            got = part.stat().st_size if part.exists() else 0
            part.unlink(missing_ok=True)
            raise IOError(f"assembled size mismatch: {got}/{total}")
        os.replace(part, dest)
        shutil.rmtree(parts_dir, ignore_errors=True)
        _report(force=True)
        _newline_if_tty()
        return dest
    except _RangeUnsupported:
        if parts_dir.exists():
            shutil.rmtree(parts_dir, ignore_errors=True)
        raise


def _download_single(
    url: str,
    dest: Path,
    part: Path,
    *,
    request_url: str | None = None,
    request_headers: dict[str, str] | None = None,
    progress_cb: ProgressCallback | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    max_attempts: int = 4,
) -> Path:
    """Single-stream resumable download (used for small files and as fallback)."""
    import requests

    req_url = request_url or url
    base_headers = {"User-Agent": _USER_AGENT}
    if request_headers:
        base_headers.update(request_headers)
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            headers = dict(base_headers)
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(req_url, stream=True, timeout=timeout, allow_redirects=True, headers=headers) as resp:
                if offset > 0 and resp.status_code == 416:
                    part.unlink(missing_ok=True)
                    offset = 0
                    resp.close()
                    headers.pop("Range", None)
                    resp = requests.get(req_url, stream=True, timeout=timeout, allow_redirects=True, headers=headers)
                if offset > 0 and resp.status_code == 206:
                    content_range = resp.headers.get("content-range", "")
                    tail = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
                    total = int(tail) if tail.isdigit() else 0
                    done = offset
                    mode = "ab"
                else:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or 0)
                    done = 0
                    mode = "wb"
                with resp, open(part, mode) as fh:
                    if progress_cb:
                        progress_cb(done, total)
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb(done, total)
            if total and done < total:
                raise IOError(f"连接提前结束: 已下载 {done}/{total} 字节")
            if part.stat().st_size < 1024:
                raise ModelDownloadError(f"下载内容过小，可能不是有效模型文件: {url}")
            os.replace(part, dest)
            _newline_if_tty()
            return dest
        except ModelDownloadError:
            part.unlink(missing_ok=True)
            _newline_if_tty()
            raise
        except Exception as exc:  # noqa: BLE001 - requests/network errors vary
            last_error = exc
            _newline_if_tty()
            if part.exists() and part.stat().st_size < 1024:
                part.unlink(missing_ok=True)
            if attempt < max_attempts:
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            break
    raise ModelDownloadError(
        f"模型下载失败: {url}\n原因: {type(last_error).__name__}: {last_error}\n"
        f"已保留未完成分片（如有）: {part}\n"
        f"请检查网络连接后重试（会自动续传），或手动下载压缩包保存为: {dest}"
    )


def download_file(
    url: str,
    dest: Path,
    *,
    progress_cb: ProgressCallback | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    max_attempts: int = 4,
) -> Path:
    """Download ``url`` to ``dest`` reliably.

    - Large files (>=16 MiB) use parallel, resumable HTTP Range chunks when the
      server advertises a size; this avoids hour-long single-connection stalls.
    - Smaller files use a single resumable stream.
    - Official GitHub release URLs are first tried through the GitHub REST API
      asset endpoint (same official release; helps when github.com is sluggish)
      and fall back to the canonical release URL.
    - ``dest`` is only created atomically after the full payload is received;
      partial data lives alongside it (``.part`` / ``.parts/``) for resume.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    request_url = url
    request_headers: dict[str, str] | None = None
    remote_total: int | None = None
    accepts_ranges = False
    api_url = _github_release_asset_api_url(url)
    if api_url:
        # Prefer a cached signed CDN redirect (one API call, reused for all chunks).
        signed_url = _load_cached_signed_url(dest, api_url)
        if not signed_url:
            signed_url = _resolve_signed_asset_url(api_url, {"Accept": "application/octet-stream"})
            if signed_url:
                _save_cached_signed_url(dest, api_url, signed_url)
        if signed_url:
            remote_total, accepts_ranges = _probe_remote_size(signed_url)
            if remote_total:
                request_url, request_headers = signed_url, None
    if not remote_total:
        request_url = url
        request_headers = None
        remote_total, accepts_ranges = _probe_remote_size(url)
    use_parallel = bool(remote_total and remote_total >= PARALLEL_DOWNLOAD_THRESHOLD)
    if use_parallel and remote_total is not None:
        try:
            return _download_parallel(
                url, dest, remote_total,
                request_url=request_url, request_headers=request_headers,
                progress_cb=progress_cb, timeout=timeout,
            )
        except _RangeUnsupported:
            pass  # fall through to single-stream download
        except ModelDownloadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelDownloadError(
                f"模型下载失败: {url}\n原因: {type(exc).__name__}: {exc}\n"
                f"未完成分片已保留: {dest.with_name(dest.name + '.parts')}\n"
                f"请检查网络连接后重试（会自动续传），或手动下载压缩包保存为: {dest}"
            ) from exc
    return _download_single(
        url, dest, part, request_url=request_url, request_headers=request_headers,
        progress_cb=progress_cb, timeout=timeout, max_attempts=max_attempts,
    )

def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for member in zf.infolist():
        name = member.filename
        target = (dest / name).resolve()
        if target != dest and dest not in target.parents:
            raise ModelDownloadError(f"模型压缩包包含不安全的路径: {name}")
    zf.extractall(dest)


def insightface_model_dir(root: Path, name: str) -> Path:
    return Path(root) / "models" / name


def insightface_model_ready(root: Path, name: str) -> bool:
    model_dir = insightface_model_dir(root, name)
    if not model_dir.is_dir():
        return False
    required = REQUIRED_INSIGHTFACE_FILES.get(name)
    if required:
        return all((model_dir / f).is_file() and (model_dir / f).stat().st_size > 1024 for f in required)
    return any(p.stat().st_size > 1024 for p in model_dir.glob("*.onnx"))


def _zip_has_required_onxx(zip_path: Path, name: str) -> bool:
    """Cheap structure check for an already-downloaded package zip."""
    try:
        if not zip_path.is_file() or zip_path.stat().st_size < 1024 or not zipfile.is_zipfile(zip_path):
            return False
        with zipfile.ZipFile(zip_path) as zf:
            names = {Path(n).name for n in zf.namelist()}
        required = REQUIRED_INSIGHTFACE_FILES.get(name)
        if required:
            return all(f in names for f in required)
        return any(n.endswith(".onnx") for n in names)
    except Exception:  # noqa: BLE001
        return False


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _zip_checksum_ok(zip_path: Path, zip_name: str) -> bool:
    expected = KNOWN_ZIP_SHA256.get(zip_name)
    if not expected:
        return True
    return _sha256_of_file(zip_path) == expected


def ensure_insightface_model(
    root: Path, name: str, *, progress_cb: ProgressCallback | None = None
) -> Path:
    """Ensure the official InsightFace model package exists locally; download once if absent."""
    root = Path(root).expanduser().resolve()
    model_dir = insightface_model_dir(root, name)
    if insightface_model_ready(root, name):
        return model_dir

    url = f"{INSIGHTFACE_BASE_URL}/{name}.zip"
    zip_path = root / "models" / f"{name}.zip"
    extract_dir = root / "models" / f".extract_{name}_{os.getpid()}"
    try:
        # Reuse a valid zip already downloaded (e.g. by the official downloader or manually).
        if zip_path.exists() and _zip_has_required_onxx(zip_path, name) and not _zip_checksum_ok(zip_path, name):
            zip_path.unlink(missing_ok=True)
        if not _zip_has_required_onxx(zip_path, name):
            zip_path.unlink(missing_ok=True)
            download_file(url, zip_path, progress_cb=progress_cb)
            if not _zip_checksum_ok(zip_path, name):
                zip_path.unlink(missing_ok=True)
                raise ModelDownloadError(
                    f"模型压缩包 SHA-256 校验失败（文件损坏或被篡改）: {url}\n"
                    "已删除该文件，请重新运行下载。"
                )
        if not zipfile.is_zipfile(zip_path):
            raise ModelDownloadError(f"下载的模型文件不是有效 ZIP: {zip_path}")
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()
            if bad is not None:
                zip_path.unlink(missing_ok=True)
                raise ModelDownloadError(
                    f"模型压缩包校验失败（损坏成员: {bad}），已删除损坏压缩包；请重新运行以再次下载。"
                )
            _safe_extract(zf, extract_dir)
        if not any(extract_dir.glob("*.onnx")):
            raise ModelDownloadError(f"模型压缩包中未找到 .onnx 文件: {zip_path}")
        if model_dir.exists():
            shutil.rmtree(model_dir)
        os.replace(extract_dir, model_dir)
        zip_path.unlink(missing_ok=True)
        if not insightface_model_ready(root, name):
            raise ModelDownloadError(
                f"模型解压后缺少必要文件（需要 {REQUIRED_INSIGHTFACE_FILES.get(name, ('*.onnx',))}）: {model_dir}"
            )
        return model_dir
    except ModelDownloadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelDownloadError(
            f"模型准备失败: {url}\n原因: {type(exc).__name__}: {exc}\n目标目录: {model_dir}"
        ) from exc
    finally:
        if extract_dir.exists():
            shutil.rmtree(extract_dir, ignore_errors=True)


def opencv_model_ready(path: Path) -> bool:
    return Path(path).is_file() and Path(path).stat().st_size > 50_000


def ensure_opencv_models(
    yunet_path: Path, sface_path: Path, *, progress_cb: ProgressCallback | None = None
) -> tuple[Path, Path]:
    """Ensure YuNet + SFace ONNX files exist (fallback backend)."""
    for path in (Path(yunet_path), Path(sface_path)):
        if opencv_model_ready(path):
            continue
        url = OPENCV_MODEL_URLS.get(path.name)
        if url is None:
            raise ModelDownloadError(f"未知的 OpenCV 模型文件，无法自动下载: {path.name}")
        if path.exists() and path.stat().st_size <= 50_000:
            path.unlink(missing_ok=True)
        download_file(url, path, progress_cb=progress_cb)
        if not opencv_model_ready(path):
            path.unlink(missing_ok=True)
            raise ModelDownloadError(f"OpenCV 模型文件无效或下载不完整: {path}")
    return Path(yunet_path), Path(sface_path)
