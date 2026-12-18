"""Environment / model diagnostics for `main.py doctor`."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import benchmark
from .config import FaceReelConfig
from .errors import FaceReelError
from .face_engine import create_engine, runtime_environment
from .ffmpeg_utils import ffmpeg_status
from .media import heic_available
from .report import now_iso
from .model_store import (
    ensure_insightface_model,
    ensure_opencv_models,
    insightface_model_ready,
    opencv_model_ready,
    stderr_download_progress,
)


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ffmpeg_check(checks: list[Check]) -> None:
    status = ffmpeg_status()
    if not status["available"]:
        checks.append(Check(
            "FFmpeg / ffprobe", "fail", "未找到 ffmpeg 或 ffprobe",
            "macOS 安装: brew install ffmpeg；或设置 FFMPEG_BIN / FFPROBE_BIN。",
        ))
        return
    try:
        ver = subprocess.run([str(status["ffmpeg"]), "-version"], capture_output=True, text=True, timeout=15)
        first = (ver.stdout or "").splitlines()[0] if ver.stdout else "unknown"
        enc = subprocess.run([str(status["ffmpeg"]), "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15)
        text = enc.stdout or ""
        has_x264 = bool(re.search(r"\blibx264\b", text))
        has_aac = bool(re.search(r"\baac\b", text))
        detail = f"{first} | libx264={'yes' if has_x264 else 'NO'} aac={'yes' if has_aac else 'NO'}"
        if has_x264 and has_aac:
            checks.append(Check("FFmpeg / ffprobe", "ok", detail, f"ffmpeg={status['ffmpeg']} ffprobe={status['ffprobe']}"))
        else:
            checks.append(Check(
                "FFmpeg / ffprobe", "fail", detail,
                "片段导出需要 libx264 与 aac 编码器（H.264/AAC，MP4）。请安装完整版 FFmpeg（brew install ffmpeg）。",
            ))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("FFmpeg / ffprobe", "fail", f"执行失败: {exc}"))


def run_doctor(config: FaceReelConfig, *, download: bool = True) -> dict[str, Any]:
    """Inspect environment, model files, providers and perform a real model load."""
    checks: list[Check] = []

    # ---- Platform / Python ----
    py_ok = sys.version_info[:2] == (3, 12)
    venv = sys.prefix != sys.base_prefix
    machine = platform.machine()
    checks.append(Check(
        "系统与架构",
        "ok" if machine == "arm64" else "warn",
        f"{platform.system()} {platform.release()} · {machine} · {platform.processor() or 'Apple Silicon'}",
        "" if machine == "arm64" else "当前并非原生 arm64，请确认没有在 Rosetta 下运行。",
    ))
    checks.append(Check(
        "Python 与虚拟环境",
        "ok" if (py_ok and venv) else ("warn" if py_ok else "fail"),
        f"Python {platform.python_version()} ({machine}) · {sys.executable} · venv={'yes' if venv else 'NO'}",
        "" if (py_ok and venv) else "建议使用 uv 管理的 Python 3.12 独立虚拟环境（uv sync）。",
    ))

    # ---- Packages ----
    versions = benchmark.package_versions()
    critical = ["numpy", "onnxruntime", "opencv-python", "pillow", "pyyaml", "rich", "psutil"]
    if config.backend == "insightface":
        critical += ["insightface", "onnx", "scikit-image"]
    missing = [p for p in critical if not versions.get(p)]
    pkg_detail = " · ".join(f"{k} {v}" for k, v in versions.items() if v and k in critical)
    checks.append(Check(
        "Python 依赖", "fail" if missing else "ok",
        (f"缺失: {', '.join(missing)} · " if missing else "") + pkg_detail,
        "运行 uv sync 重新安装依赖。" if missing else "",
    ))

    # ---- HEIC ----
    if heic_available():
        checks.append(Check("HEIC 解码 (pillow-heif)", "ok", f"可用 · pillow-heif {versions.get('pillow-heif')}"))
    else:
        checks.append(Check(
            "HEIC 解码 (pillow-heif)", "warn", "不可用：iPhone HEIC 照片将无法解码，JPG/PNG 不受影响",
            "uv sync 安装 pillow-heif；若不可用可先用 macOS 预览导出为 JPG。",
        ))

    # ---- ONNX Runtime providers ----
    rt = runtime_environment()
    available = rt.get("onnxruntime_available_providers", [])
    selected = config.providers
    coreml = bool(rt.get("coreml_available"))
    if config.backend == "insightface":
        missing_prov = [p for p in selected if p not in available]
        detail = (
            f"可用: {', '.join(available) or '—'} · 配置选择: {', '.join(selected)} · "
            f"CoreMLExecutionProvider={'可用（默认未启用）' if coreml else '当前 onnxruntime 不提供'}"
        )
        checks.append(Check(
            "ONNX Runtime 推理后端", "fail" if missing_prov else "ok", detail,
            f"不可用的 provider: {missing_prov}；请修改 config.yaml 的 runtime.providers。" if missing_prov else "",
        ))
    else:
        checks.append(Check(
            "推理后端", "ok",
            f"OpenCV 备用后端 (YuNet + SFace, CPU DNN) · ONNX Runtime 可用: {', '.join(available) or '—'}",
        ))

    # Only the explicitly configured providers are ever passed to ONNX Runtime.
    # In particular, FaceReel never selects AzureExecutionProvider or any remote EP.

    # ---- Model files (download once if allowed) ----
    engine_loaded: dict[str, Any] | None = None
    model_dir: str | None = None
    ready = False
    try:
        if config.backend == "insightface":
            name = str(config.section("models")["insightface"]["name"])
            model_dir = str(config.models_root / "models" / name)
            ready = insightface_model_ready(config.models_root, name)
            if not ready:
                if download:
                    checks.append(Check("模型文件", "warn", f"本地缺少 {name}，正在下载到 {model_dir}（仅首次需要）…"))
                    cb = stderr_download_progress(f"下载 {name}")
                    ensure_insightface_model(config.models_root, name, progress_cb=cb)
                    ready = True
                else:
                    checks.append(Check(
                        "模型文件", "fail", f"未找到 {name} 模型: {model_dir}",
                        "去掉 --no-download 重新运行 doctor，或运行一次 search 自动下载。",
                    ))
            if ready:
                files = sorted(p.name for p in (Path(model_dir)).glob("*.onnx"))
                checks.append(Check("模型文件", "ok", f"{name} 已就绪 · {model_dir} · {len(files)} 个 ONNX 文件"))
        else:
            yunet, sface = config.opencv_paths()
            model_dir = str(yunet.parent)
            ready = opencv_model_ready(yunet) and opencv_model_ready(sface)
            if not ready and download:
                cb = stderr_download_progress("下载 YuNet + SFace")
                ensure_opencv_models(yunet, sface, progress_cb=cb)
                ready = True
            if ready:
                checks.append(Check("OpenCV 模型文件", "ok", f"YuNet + SFace 已就绪 · {model_dir}"))
            else:
                checks.append(Check("OpenCV 模型文件", "fail", "YuNet / SFace 模型缺失", "重新运行 doctor 以下载。"))
        # Remove the transient "downloading" warning entry if the download succeeded.
        checks[:] = [
            c for c in checks
            if not (c.name == "模型文件" and c.status == "warn" and "正在下载" in c.detail and ready)
        ]
    except Exception as exc:  # noqa: BLE001
        checks.append(Check(
            "模型文件", "fail", f"准备失败: {exc}",
            "检查网络后重试，或手动下载模型压缩包解压到上述 models 目录（README 有说明）。",
        ))
        ready = False

    # ---- Real model load + warm-up ----
    smoke: dict[str, Any] | None = None
    if ready:
        try:
            engine = create_engine(config, load=False, progress_cb=None)
            t0 = time.perf_counter()
            engine.load()
            wall = time.perf_counter() - t0
            info = engine.info.to_dict()
            engine_loaded = info
            active = info.get("providers_active") or []
            requested = info.get("providers_requested") or []
            fallback_note = ""
            status = "ok"
            hint = ""
            if config.backend == "insightface" and requested and not any(p in active for p in requested):
                status = "warn"
                hint = "请求的 Execution Provider 未出现在已加载模型的 session 中，实际可能回退到 CPU。"
                fallback_note = " · 注意: 请求的 provider 未生效"
            checks.append(Check(
                "模型加载与预热", status,
                f"{info['model_name']} · 特征 {info['embedding_dim']} 维 · 实际 provider: {', '.join(active) or '—'} · "
                f"加载(含预热) {wall:.2f}s{fallback_note}",
                hint,
            ))
            # Blank-frame inference exercises the full analyze() path (no real face).
            blank = __import__("numpy").zeros((160, 160, 3), dtype="uint8")
            t1 = time.perf_counter()
            res = engine.analyze(blank)
            smoke = {
                "ok": True, "seconds": round(time.perf_counter() - t1, 4), "faces": len(res.faces),
                "note": "Blank 160x160 test frame; validates inference path only, no face expected.",
            }
            checks.append(Check("推理冒烟测试", "ok", f"空白测试帧推理成功 · {smoke['seconds']:.3f}s · 检出人脸 {smoke['faces']}"))
        except FaceReelError as exc:
            checks.append(Check("模型加载与预热", "fail", str(exc), "查看上方模型文件/依赖检查；必要时删除 models 下损坏的模型后重新下载。"))
        except Exception as exc:  # noqa: BLE001
            checks.append(Check("模型加载与预热", "fail", f"{type(exc).__name__}: {exc}"))

    # ---- Baidu Netdisk Open Platform (optional remote media source) ----
    try:
        from .baidu_pan import (
            ENV_APP_ID,
            ENV_APP_KEY,
            ENV_SECRET_KEY,
            BaiduTokenStore,
            default_token_file,
        )

        missing_env = [k for k in (ENV_APP_ID, ENV_APP_KEY, ENV_SECRET_KEY) if not (os.environ.get(k) or "").strip()]
        token_path = default_token_file()
        token_exists = token_path.is_file()
        if missing_env:
            checks.append(Check(
                "百度网盘（可选）", "warn",
                f"未配置凭证环境变量: {', '.join(missing_env)}",
                "仅在使用 --baidu-dir 检索百度网盘时需要；把 BAIDU_PAN_APP_ID / APP_KEY / SECRET_KEY 放入环境变量后重开终端。",
            ))
        elif not token_exists:
            checks.append(Check(
                "百度网盘（可选）", "warn",
                f"凭证已配置，但尚未完成 OAuth 授权（令牌文件不存在: {token_path}）",
                "运行 uv run python main.py baidu auth 完成一次授权。",
            ))
        else:
            rec = BaiduTokenStore(token_path).load() or {}
            expires_at = float(rec.get("expires_at") or 0)
            expired = expires_at <= time.time()
            has_refresh = bool(rec.get("refresh_token"))
            app_ok = rec.get("app_id") in (None, os.environ.get(ENV_APP_ID, "").strip())
            if app_ok and (not expired or has_refresh):
                from datetime import datetime, timezone

                exp_text = datetime.fromtimestamp(expires_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if expires_at else "—"
                detail = f"凭证已配置 · 令牌文件 {token_path} · access_token 有效期至 {exp_text}"
                if expired:
                    detail += "（已过期，将在首次调用时自动刷新）"
                checks.append(Check("百度网盘（可选）", "ok", detail))
            else:
                checks.append(Check(
                    "百度网盘（可选）", "warn",
                    f"令牌存在但不可用（{'AppID 不匹配' if not app_ok else '已过期且无 refresh_token'}）",
                    "运行 uv run python main.py baidu auth 重新授权。",
                ))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("百度网盘（可选）", "warn", f"检查失败: {type(exc).__name__}: {exc}"))

    # ---- Output directory writable ----
    try:
        out_dir = config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out_dir, prefix=".doctor_", delete=True) as fh:
            fh.write(b"ok")
        checks.append(Check("输出目录可写", "ok", str(out_dir)))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("输出目录可写", "fail", f"{config.output_dir}: {exc}", "检查目录权限或修改 config.yaml 的 output.dir。"))

    ok = all(c.status != "fail" for c in checks)
    return {
        "ok": ok,
        "generated_at": now_iso(),
        "checks": [c.to_dict() for c in checks],
        "providers_available": available,
        "coreml_available": coreml,
        "providers_selected": selected,
        "backend": config.backend,
        "model_dir": model_dir,
        "engine": engine_loaded,
        "smoke_test": smoke,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "packages": versions,
        },
    }
