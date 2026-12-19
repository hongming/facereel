"""Command-line interface for FaceReel (doctor / search / benchmark / evaluate / clean)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import FaceReelConfig, load_config
from .errors import (
    BaiduAuthError,
    BaiduError,
    ConfigError,
    EvaluationError,
    FaceReelError,
    FFmpegMissingError,
    GroundTruthError,
    InputDirectoryError,
    LiveError,
    MediaDecodeError,
    ModelError,
    ReferenceBuildError,
)
from .progress import RichProgress, SimplePrintProgress

SAMPLE_FPS_CHOICES = [1.0, 2.0, 5.0, 10.0]


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="配置文件路径（默认 ./config.yaml）")

    parser = argparse.ArgumentParser(
        prog="facereel",
        description="FaceReel — 本地、离线优先的人脸参考素材检索 MVP（照片 + 视频）。",
    )
    parser.add_argument("--version", action="version", version=f"FaceReel {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", parents=[common], help="检查系统、依赖、FFmpeg、推理后端与模型加载")
    p_doc.add_argument("--no-download", action="store_true", help="不自动下载缺失的模型（仅检查）")
    p_doc.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")

    # search
    p_search = sub.add_parser("search", parents=[common], help="按参考人物检索图片和/或视频并生成报告")
    p_search.add_argument("--reference", required=True, help="参考人物照片目录，例如 data/reference/person_001")
    p_search.add_argument("--images", default=None, help="待检索图片目录（递归扫描 JPG/JPEG/PNG/HEIC）")
    p_search.add_argument("--videos", default=None, help="待检索视频目录（递归扫描 MP4/MOV/M4V）")
    p_search.add_argument(
        "--baidu-dir", default=None,
        help="百度网盘授权目录（递归检索，需先运行 `main.py baidu auth`；不能与 --images/--videos 同时使用）",
    )
    p_search.add_argument(
        "--baidu-kind", choices=["all", "images", "videos"], default="all",
        help="--baidu-dir 下检索的媒体类型：all=图片+视频（默认）、images、videos",
    )
    p_search.add_argument(
        "--sample-fps", type=float, choices=SAMPLE_FPS_CHOICES, default=None,
        help="视频每秒采样分析帧数，可选 1/2/5/10（默认读取 config.yaml，初始为 2）",
    )
    p_search.add_argument("--merge-gap-seconds", type=float, default=None, help="命中帧合并最大间隔秒数（默认 2.0）")
    p_search.add_argument("--minimum-hits", type=int, default=None, help="片段升级为候选所需最少命中帧数（默认 2）")
    p_search.add_argument("--clip-padding-before", type=float, default=None, help="导出片段向前留白秒数（默认 3.0）")
    p_search.add_argument("--clip-padding-after", type=float, default=None, help="导出片段向后留白秒数（默认 3.0）")
    p_search.add_argument("--export-clips", action="store_true", help="启用 FFmpeg 自动导出命中视频片段（默认关闭）")
    p_search.add_argument("--candidate-threshold", type=float, default=None, help="覆盖候选阈值（余弦相似度，须小于等于 strong 阈值）")
    p_search.add_argument("--strong-match-threshold", type=float, default=None, help="覆盖高相似度阈值（余弦相似度）")
    p_search.add_argument("--output", default=None, help="输出目录（默认读取 config.yaml 的 output.dir）")
    p_search.add_argument("--plain", action="store_true", help="不使用 Rich 进度条，仅输出简单日志")

    # live
    p_live = sub.add_parser(
        "live", parents=[common],
        help="单路实时视频流预览：本机摄像头或 RTSP，多人参考时一帧可画多个框",
    )
    p_live.add_argument(
        "--reference", required=True,
        help="参考人物照片目录（如 data/reference/person_001），或包含多个 person_* 子目录的父目录（如 data/reference）",
    )
    p_live.add_argument(
        "--source", default="0",
        help="视频源：本机摄像头编号（默认 0）、avfoundation:N 或 RTSP/视频流 URL",
    )
    p_live.add_argument("--camera-fps", type=float, default=30.0, help="摄像头采集帧率（默认 30）")
    p_live.add_argument("--width", type=int, default=1280, help="分析画面宽度（默认 1280）")
    p_live.add_argument("--height", type=int, default=720, help="分析画面高度（默认 720）")
    p_live.add_argument(
        "--sample-fps", type=float, default=2.0,
        help="每秒最多分析帧数（默认 2；摄像头实时流按实际到达帧抽样）",
    )
    p_live.add_argument("--duration", type=float, default=0.0, help="运行秒数；0 表示直到按 q 或 Ctrl+C")
    p_live.add_argument("--no-show", action="store_true", help="不打开预览窗口（仍可保存命中截图）")
    p_live.add_argument("--output", default=None, help="命中截图目录（默认 output/live）")
    p_live.add_argument("--no-save", action="store_true", help="不保存命中截图")
    p_live.add_argument("--max-snapshots", type=int, default=5, help="最多保存多少张带时间戳的命中截图（默认 5）")
    p_live.add_argument("--candidate-threshold", type=float, default=None, help="覆盖候选阈值（余弦相似度）")
    p_live.add_argument("--strong-match-threshold", type=float, default=None, help="覆盖高相似度阈值（余弦相似度）")
    p_live.add_argument(
        "--match-margin", type=float, default=0.05,
        help="多人匹配时最高分与第二人分数的最小差值；低于该值标为待复核（默认 0.05）",
    )

    # benchmark
    p_bench = sub.add_parser("benchmark", parents=[common], help="测量实际处理性能并写入 benchmark.json")
    p_bench.add_argument("--videos", required=True, help="性能测试使用的视频目录")
    p_bench.add_argument(
        "--duration", type=float, default=60.0,
        help="每段视频仅分析前 N 秒；0 表示分析完整视频（默认 60）",
    )
    p_bench.add_argument(
        "--sample-fps", type=float, choices=SAMPLE_FPS_CHOICES, default=None,
        help="视频每秒采样分析帧数，可选 1/2/5/10（默认读取 config.yaml）",
    )
    p_bench.add_argument("--reference", default=None, help="可选：用于匹配的真实参考照片目录；省略时使用合成的非身份测试向量")
    p_bench.add_argument("--images", default=None, help="可选：同时测试图片目录的平均处理耗时与每秒处理张数")
    p_bench.add_argument("--output", default=None, help="输出目录（benchmark.json 写入其 reports 子目录）")
    p_bench.add_argument("--json", action="store_true", help="将 benchmark 结果以 JSON 打印到终端")
    p_bench.add_argument("--plain", action="store_true", help="不使用 Rich 进度条")

    # evaluate
    p_eval = sub.add_parser("evaluate", parents=[common], help="用人工标注离线比较不同阈值（不重复推理）")
    p_eval.add_argument("--observations", default=None, help="observations.json 路径（默认 <output>/reports/observations.json）")
    p_eval.add_argument("--ground-truth", default="data/ground_truth.csv", help="人工标注 CSV（默认 data/ground_truth.csv）")
    p_eval.add_argument("--thresholds", default=None, help="逗号分隔的余弦阈值列表，例如 0.30,0.35,0.40,0.50；省略则自动扫描")
    p_eval.add_argument("--merge-gap-seconds", type=float, default=None, help="覆盖 observations 中记录的时间段合并间隔")
    p_eval.add_argument("--output", default=None, help="评估输出目录（写入 <目录>/reports/evaluation.json；默认 config 的 output.dir）。也可直接给出 .json 文件路径")
    p_eval.add_argument("--json", action="store_true", help="将评估结果以 JSON 打印到终端")

    # clean
    p_clean = sub.add_parser("clean", parents=[common], help="清理 output 下生成的报告、截图和片段（不触碰任何输入素材）")
    p_clean.add_argument("--yes", action="store_true", help="跳过确认提示")
    p_clean.add_argument("--output", default=None, help="输出目录（默认读取 config.yaml）")

    # baidu
    p_baidu = sub.add_parser("baidu", help="百度网盘开放平台：OAuth 授权、状态、目录检查（令牌只保存在本机）")
    baidu_sub = p_baidu.add_subparsers(dest="baidu_command", required=True)
    p_bauth = baidu_sub.add_parser("auth", parents=[common], help="完成 OAuth 授权并保存令牌（一次性）")
    p_bauth.add_argument("--redirect-uri", default=None, help="OAuth 回调地址（默认 config.yaml 的 baidu.redirect_uri 或 oob）")
    p_bauth.add_argument("--code", default=None, help="直接提供授权码或完整回调 URL（跳过浏览器与交互输入）")
    p_bauth.add_argument("--no-open", action="store_true", help="不自动打开浏览器，仅打印授权 URL")
    p_bstat = baidu_sub.add_parser("status", parents=[common], help="查看授权状态与当前授权用户（不打印令牌）")
    p_bstat.add_argument("--json", action="store_true", help="以 JSON 输出")
    p_bls = baidu_sub.add_parser("ls", parents=[common], help="列出百度网盘目录，确认授权与路径")
    p_bls.add_argument("path", help="网盘绝对目录，例如 /我的资源/测试素材")
    p_bls.add_argument("--recursive", action="store_true", help="递归列出支持的图片/视频文件")
    p_bls.add_argument("--limit", type=int, default=None, help="非递归列出的最大条数（默认 baidu.list_limit，最大 1000）")
    p_bls.add_argument("--json", action="store_true", help="以 JSON 输出")
    p_bout = baidu_sub.add_parser("logout", parents=[common], help="删除本机保存的百度网盘令牌")
    for _p in (p_bauth, p_bstat, p_bls, p_bout):
        _p.add_argument("--plain", action="store_true", help=argparse.SUPPRESS)

    return parser


def _console() -> Any:
    from rich.console import Console

    return Console(highlight=False)


def _esc(value: Any) -> str:
    from rich.markup import escape

    return escape(str(value))


def _exit_code(exc: BaseException) -> int:
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, ModelError):
        return 3
    if isinstance(exc, FFmpegMissingError):
        return 4
    if isinstance(exc, BaiduError):
        return 5
    if isinstance(exc, LiveError):
        return 2
    if isinstance(exc, (ConfigError, ReferenceBuildError, InputDirectoryError, GroundTruthError, EvaluationError)):
        return 2
    return 1


def _print_exception(console: Any, exc: BaseException) -> int:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    code = _exit_code(exc)
    if isinstance(exc, ReferenceBuildError):
        console.print(Panel(_esc(str(exc)), title="参考人物注册失败", border_style="red", expand=False))
        photos = getattr(exc, "photos", None) or []
        if photos:
            table = Table(title="参考照片逐张结果", box=box.SIMPLE_HEAVY, show_lines=False)
            table.add_column("照片", style="bold")
            table.add_column("结果")
            table.add_column("说明")
            for p in photos:
                status = {"used": "已使用", "rejected": "未使用", "failed": "失败"}.get(p.get("status"), str(p.get("status")))
                table.add_row(_esc(p.get("file", "")), _esc(status), _esc(p.get("reason") or "—"))
            console.print(table)
        return code
    if isinstance(exc, ModelError):
        title = "模型 / 推理后端错误"
    elif isinstance(exc, BaiduAuthError):
        title = "百度网盘未授权 / 授权失效"
    elif isinstance(exc, BaiduError):
        title = "百度网盘错误"
    elif isinstance(exc, FFmpegMissingError):
        title = "FFmpeg 不可用"
    elif isinstance(exc, LiveError):
        title = "实时视频流错误"
    elif isinstance(exc, (ConfigError, GroundTruthError, EvaluationError)):
        title = "配置或输入错误"
    elif isinstance(exc, MediaDecodeError):
        title = "媒体解码错误"
    else:
        title = "错误"
    console.print(Panel(_esc(str(exc)), title=title, border_style="red", expand=False))
    return code


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
def _cmd_doctor(args: argparse.Namespace, console: Any) -> int:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    from .doctor import run_doctor

    config = load_config(args.config)
    result = run_doctor(config, download=not args.no_download)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1

    console.print(Panel(
        f"[bold]FaceReel 环境检查[/bold] · 引擎后端 [cyan]{_esc(result['backend'])}[/cyan] · v{__version__}",
        border_style="cyan", expand=False,
    ))
    table = Table(box=box.SIMPLE_HEAVY, show_lines=False)
    table.add_column("检查项", style="bold", no_wrap=True)
    table.add_column("状态", no_wrap=True)
    table.add_column("详情", overflow="fold")
    badge = {"ok": "[green]✓ 通过[/green]", "warn": "[yellow]! 提示[/yellow]", "fail": "[red]✗ 失败[/red]"}
    for c in result["checks"]:
        table.add_row(_esc(c["name"]), badge.get(c["status"], c["status"]), _esc(c["detail"]))
    console.print(table)
    hints = [c for c in result["checks"] if c["status"] != "ok" and c.get("hint")]
    if hints:
        console.print("[yellow]建议 / 说明:[/yellow]")
        for c in hints:
            console.print(f"  • [bold]{_esc(c['name'])}[/bold]: {_esc(c['hint'])}")
    console.print(
        f"ONNX Runtime 可用 Execution Providers: [cyan]{_esc(', '.join(result['providers_available']) or '—')}[/cyan]"
    )
    console.print(
        f"CoreMLExecutionProvider: [cyan]{'可用（默认未启用，不强制使用）' if result['coreml_available'] else '当前环境不可用'}[/cyan] · "
        f"配置选择: [cyan]{_esc(', '.join(result['providers_selected']))}[/cyan] · "
        "[dim]FaceReel 只传递配置中显式选择的本地 provider，不会自动选用 Azure 等远程 EP。[/dim]"
    )
    eng = result.get("engine")
    if eng:
        console.print(
            f"实际加载: [bold]{_esc(eng['model_name'])}[/bold] · 实际 provider: "
            f"[green]{_esc(', '.join(eng.get('providers_active') or []) or '—')}[/green] · "
            f"特征 {eng['embedding_dim']} 维 · 模型目录 {_esc(eng.get('model_dir') or '—')}"
        )
    if result["ok"]:
        console.print("[bold green]✓ 环境检查通过，可以开始检索。[/bold green]")
    else:
        console.print("[bold red]✗ 环境检查未通过，请先处理上面的失败项。[/bold red]")
    return 0 if result["ok"] else 1


# --------------------------------------------------------------------------- #
# live
# --------------------------------------------------------------------------- #
def _cmd_live(args: argparse.Namespace, console: Any) -> int:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    from .live import run_live

    config = load_config(args.config)
    if args.duration < 0:
        console.print("[red]--duration 不能为负数（0 表示一直运行到按 q 或 Ctrl+C）。[/red]")
        return 2
    if args.max_snapshots < 0:
        console.print("[red]--max-snapshots 不能为负数。[/red]")
        return 2
    if not (0.0 <= args.match_margin <= 2.0):
        console.print("[red]--match-margin 必须在 0 到 2 之间（余弦相似度差值）。[/red]")
        return 2
    stats = run_live(
        reference_dir=args.reference,
        source=args.source,
        config=config,
        width=args.width,
        height=args.height,
        sample_fps=args.sample_fps,
        camera_fps=args.camera_fps,
        duration=(args.duration if args.duration > 0 else None),
        show=not args.no_show,
        output_dir=args.output,
        save_snapshots=not args.no_save,
        max_snapshots=args.max_snapshots,
        candidate_threshold=args.candidate_threshold,
        strong_match_threshold=args.strong_match_threshold,
        match_margin=args.match_margin,
        log=lambda msg: console.print(f"[cyan]{_esc(msg)}[/cyan]"),
    )
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("项目", style="dim", no_wrap=True)
    table.add_column("结果", overflow="fold")
    people = stats.person_ids or [stats.person_id]
    people_label = "、".join(_esc(pid) for pid in people)
    if len(people) > 1:
        people_label += f"（{len(people)} 人）"
    table.add_row("参考人物", f"[bold]{people_label}[/bold]")
    table.add_row("模型", f"{_esc(stats.model_name)} · {_esc(stats.provider)}")
    table.add_row(
        "阈值",
        f"candidate={stats.thresholds['candidate_threshold']:.2f} · strong={stats.thresholds['strong_match_threshold']:.2f}"
        f" · margin={stats.thresholds.get('match_margin', 0.05):.2f}",
    )
    table.add_row(
        "实时统计",
        f"处理 {stats.frames} 帧 · 检出人脸 {stats.faces_total} · 命中帧 {stats.hit_frames}"
        f"（高相似 {stats.strong_frames} / 待复核 {stats.review_frames}）· 命中框 {stats.hit_faces}"
        f"（高 {stats.strong_faces} / 复核 {stats.review_faces} / 歧义 {stats.ambiguous_faces}）"
        f"· 平均 {stats.fps:.2f} 帧/s",
    )
    best = "—" if stats.best_similarity is None else f"{stats.best_similarity:.3f}"
    table.add_row("最高相似度", best)
    if len(people) > 1:
        for pid in people:
            ps = stats.per_person[pid]
            p_best = "—" if ps.best_similarity is None else f"{ps.best_similarity:.3f}"
            table.add_row(
                f"人物 {_esc(pid)}",
                f"命中框 {ps.hit_faces}（高 {ps.strong_faces} / 复核 {ps.review_faces} / "
                f"歧义 {ps.ambiguous_faces}）· 最高 {p_best}",
            )
    table.add_row("运行时长", f"{stats.duration_seconds:.1f} 秒")
    if stats.snapshots:
        table.add_row("命中截图", _esc(stats.snapshots[-1]))
    console.print(Panel(table, title="[bold green]✓ live 运行结束[/bold green]", border_style="green", expand=False))
    return 0


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def _print_search_summary(console: Any, outcome: Any) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    data = outcome.data
    st = data["stats"]
    run = data["run"]
    thr = run["thresholds"]
    eng = run["engine"]
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("项目", style="dim", no_wrap=True)
    table.add_column("结果", overflow="fold")
    table.add_row("参考人物", f"[bold]{_esc(run['person_id'])}[/bold] · 有效参考照片 {run['reference']['usable_photos']} 张 · {_esc(run['reference']['aggregation'])}")
    table.add_row("人脸模型", f"{_esc(eng['model_name'])} · 实际 provider: {_esc(', '.join(eng.get('providers_active') or []) or '—')} · 加载 {eng['load_seconds']:.2f}s")
    bd = run.get("baidu")
    if bd:
        table.add_row(
            "百度网盘",
            f"目录 baidu://{_esc(bd['remote_dir'])} · 找到 {bd['files_found']} 个（图片 {bd['images_found']} / 视频 {bd['videos_found']}）· "
            f"下载成功 {bd['downloaded']} · 失败 {bd['download_failed']} · {bd['downloaded_bytes'] / 1e6:.1f} MB / {bd['fetch_seconds']:.2f}s"
            + ("" if bd.get("cache_kept") else " · 临时缓存已清理"),
        )
    table.add_row(
        "判定阈值",
        f"candidate={thr['candidate_threshold']:.2f} · strong={thr['strong_match_threshold']:.2f} "
        f"（{('命令行覆盖' if thr['source'] == 'cli' else 'config.yaml')}，实验参数，非准确率标准）",
    )
    table.add_row(
        "图片",
        f"扫描 {st['total_images']} 张 · 检出人脸 {st['images_faces_detected']} · 命中 "
        f"[bold]{st['hit_images']}[/bold] 张（高相似 {st['strong_images']} · 待复核 {st['review_images']}） · 失败 {st['images_failed']}",
    )
    speed = f"{st['realtime_factor']:.2f}x 实时" if st.get("realtime_factor") else "—"
    table.add_row(
        "视频",
        f"扫描 {st['total_videos']} 个 · 采样 {st['sampled_frames']} 帧 · 检出人脸 {st['video_faces_detected']} · 命中 "
        f"[bold]{st['hit_videos']}[/bold] 个视频 / {st['candidate_segments']} 个候选片段"
        f"（高相似 {st['strong_segments']} · 待复核 {st['review_segments']}） · 速度 {speed} · 失败 {st['videos_failed']}",
    )
    table.add_row("导出片段", f"{st['clips_exported']} 个" + ("" if run["settings"]["export_clips"] else "（未启用 --export-clips）"))
    table.add_row("总处理耗时", f"{st['total_processing_seconds']:.2f}s（含模型加载与参考注册；模型加载 {st['model_load_seconds']:.2f}s）")
    table.add_row("HTML 报告", f"[bold cyan]{_esc(outcome.written.get('report_html', '—'))}[/bold cyan]")
    table.add_row("数据文件", _esc(outcome.written.get("results_json", "—")))
    table.add_row("", _esc(outcome.written.get("results_csv", "—")))
    table.add_row("", _esc(outcome.written.get("benchmark_json", "—")))
    table.add_row("", _esc(outcome.written.get("observations_json", "—")))
    console.print(Panel(table, title="[bold green]✓ 检索完成[/bold green]", border_style="green", expand=False))
    if data.get("errors"):
        console.print(f"[yellow]注意: 有 {len(data['errors'])} 条文件级异常，未中断任务；详情见报告底部或 results.json 的 errors 字段。[/yellow]")


def _cmd_search(args: argparse.Namespace, console: Any) -> int:
    from .pipeline import run_search

    if args.images is None and args.videos is None and args.baidu_dir is None:
        console.print("[red]search 至少需要 --images、--videos 或 --baidu-dir 之一。[/red] 使用 `main.py search --help` 查看示例。")
        return 2
    config = load_config(args.config)
    export_clips = bool(args.export_clips or config.section("search").get("export_clips", False))
    kwargs: dict[str, Any] = dict(
        images_dir=args.images, videos_dir=args.videos,
        baidu_dir=args.baidu_dir, baidu_kind=args.baidu_kind, config=config,
        sample_fps=args.sample_fps, merge_gap_seconds=args.merge_gap_seconds, minimum_hits=args.minimum_hits,
        clip_padding_before=args.clip_padding_before, clip_padding_after=args.clip_padding_after,
        export_clips=export_clips,
        candidate_threshold=args.candidate_threshold, strong_match_threshold=args.strong_match_threshold,
        output_dir=args.output,
    )
    if sys.stdout.isatty() and not args.plain:
        with RichProgress() as progress:
            outcome = run_search(args.reference, progress=progress, **kwargs)
    else:
        outcome = run_search(args.reference, progress=SimplePrintProgress(), **kwargs)
    _print_search_summary(console, outcome)
    return 0


# --------------------------------------------------------------------------- #
# benchmark
# --------------------------------------------------------------------------- #
def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    return str(v)


def _cmd_benchmark(args: argparse.Namespace, console: Any) -> int:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    from .benchmark import run_benchmark
    from .report import write_json

    if args.duration < 0:
        console.print("[red]--duration 不能为负数（0 表示完整视频）。[/red]")
        return 2
    config = load_config(args.config)
    duration = None if args.duration == 0 else float(args.duration)
    out_dir = Path(args.output).expanduser().resolve() if args.output else config.output_dir
    kwargs = dict(
        duration=duration, sample_fps=args.sample_fps,
        reference_dir=args.reference, images_dir=args.images, output_dir=out_dir,
    )
    if sys.stdout.isatty() and not args.plain:
        with RichProgress() as progress:
            payload = run_benchmark(args.videos, config, progress=progress, **kwargs)
    else:
        payload = run_benchmark(args.videos, config, progress=SimplePrintProgress(), **kwargs)

    out_path = write_json(out_dir / "reports" / "benchmark.json", payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    perf = payload["performance"]
    settings = payload.get("settings") or {}
    model = payload.get("model") or {}
    env = payload.get("environment") or {}
    if not payload.get("videos_found"):
        console.print("[yellow]视频目录为空（或没有支持的视频），已写出空的 benchmark.json。[/yellow]")

    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("指标", style="dim", no_wrap=True)
    table.add_column("实测值", overflow="fold")
    table.add_row("模型", f"{_esc(model.get('model_name', '—'))} · 实际 provider: {_esc(', '.join(model.get('providers_active') or []) or '—')}")
    table.add_row("模型加载", f"{_fmt(perf.get('model_load_seconds'), 2)} s（含一次预热，首次运行可能包含下载）")
    table.add_row("测试规则", f"每段视频前 {settings.get('duration_limit_seconds') if settings.get('duration_limit_seconds') is not None else '完整'} 秒 · 采样 {settings.get('sample_fps')} fps · 参考来源: {_esc((payload.get('reference') or {}).get('source', '—'))}")
    table.add_row("视频处理速度", f"[bold green]{_fmt(perf.get('video_realtime_factor'), 2)}x[/bold green] 实时 · 处理 {_fmt(perf.get('video_seconds_processed'), 1)}s 视频 / 分析墙钟 {_fmt(perf.get('video_analysis_seconds'), 2)}s")
    dec = perf.get("decode_only") or {}
    if dec:
        table.add_row("仅解码速度 (FFmpeg)", f"{_fmt(dec.get('realtime_factor'), 1)}x 实时 · 解码 {_fmt(dec.get('decode_seconds'), 3)}s / {_fmt(dec.get('media_seconds'), 1)}s · {dec.get('frames', '—')} 帧（独立 pass，无 AI）")
    table.add_row("视频解码等待", f"{_fmt(perf.get('decode_wait_seconds'), 3)} s（主线程等待解码管道，与 AI 推理重叠）")
    table.add_row("人脸检测耗时", f"{_fmt(perf.get('detect_seconds'), 3)} s")
    table.add_row("特征提取耗时", f"{_fmt(perf.get('extract_seconds'), 3)} s")
    table.add_row("特征匹配耗时", f"{_fmt(perf.get('match_seconds'), 4)} s")
    table.add_row("图片处理（本次运行）", f"平均 {_fmt(perf.get('image_avg_processing_seconds'), 3)} s/张 · {_fmt(perf.get('images_per_second'), 2)} 张/秒")
    table.add_row("峰值内存", f"{_fmt(perf.get('peak_memory_mb'), 0)} MB（RSS 峰值，进程生命周期）")
    table.add_row("环境", f"{_esc(env.get('platform', '—'))} · Python {_esc(env.get('python_version', '—'))}")
    console.print(Panel(table, title="[bold]FaceReel Benchmark 实测结果[/bold]", border_style="cyan", expand=False))

    per_video = payload.get("per_video") or []
    if per_video:
        dec_map = {d.get("file"): d for d in (dec.get("per_video") or [])}
        vt = Table(title="逐视频实测", box=box.SIMPLE_HEAVY)
        vt.add_column("文件", overflow="fold")
        vt.add_column("分辨率", no_wrap=True)
        vt.add_column("时长(s)", justify="right")
        vt.add_column("处理(s)", justify="right")
        vt.add_column("采样帧", justify="right")
        vt.add_column("检出人脸", justify="right")
        vt.add_column("倍速", justify="right")
        vt.add_column("仅解码倍速", justify="right")
        vt.add_column("备注", overflow="fold")
        for v in per_video:
            d = dec_map.get(v.get("file"), {})
            note = _esc(v.get("error") or "")
            if not note and v.get("rotation"):
                note += f"旋转 {v['rotation']}°"
            if not note and v.get("is_vfr"):
                note += " VFR"
            vt.add_row(
                _esc(v.get("file", "")),
                f"{v.get('width')}×{v.get('height')}",
                _fmt(v.get("duration_seconds"), 1),
                _fmt(v.get("processed_seconds"), 1),
                str(v.get("sampled_frames", "—")),
                str(v.get("faces_detected", "—")),
                f"{_fmt(v.get('realtime_factor'), 2)}x" if v.get("realtime_factor") is not None else "—",
                f"{_fmt(d.get('realtime_factor'), 1)}x" if d.get("realtime_factor") is not None else "—",
                note or "—",
            )
        console.print(vt)

    sizes = (payload.get("face_size_distribution") or {}).get("buckets") or []
    if sizes:
        console.print("人脸宽度分布: " + " · ".join(f"{b['label']} {b['count']}" for b in sizes))
    errors = payload.get("errors") or []
    if errors:
        console.print(f"[yellow]注意: 有 {len(errors)} 条异常，详见 benchmark.json 的 errors 字段。[/yellow]")
    console.print(f"[green]✓ benchmark.json 已写入:[/green] {_esc(out_path)}")
    console.print("[dim]说明: 性能数据均为本次实测；未使用人工标注，因此不声称识别准确率。[/dim]")
    return 0


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #
def _parse_thresholds(text: str) -> list[float]:
    values: list[float] = []
    for part in text.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(float(part))
        except ValueError as exc:
            raise ConfigError(f"无法解析阈值: {part!r}（示例: --thresholds 0.30,0.35,0.40,0.50）") from exc
    if not values:
        raise ConfigError("--thresholds 不能为空")
    return values


def _cmd_evaluate(args: argparse.Namespace, console: Any) -> int:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    from .evaluation import default_thresholds, evaluate_observations, load_ground_truth
    from .report import write_json

    config = load_config(args.config)
    out_dir = config.output_dir
    obs_path = Path(args.observations).expanduser() if args.observations else out_dir / "reports" / "observations.json"
    gt_path = Path(args.ground_truth).expanduser()
    if not obs_path.exists():
        raise EvaluationError(
            f"找不到 observations 文件: {obs_path}\n请先运行一次 search 生成 observations.json。"
        )
    try:
        observations = json.loads(obs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"无法读取 observations 文件: {exc}") from exc
    gt = load_ground_truth(gt_path)
    model_key = ((observations.get("run") or {}).get("engine") or {}).get("model_key") or config.data["models"]["insightface"]["name"]
    thresholds = _parse_thresholds(args.thresholds) if args.thresholds else default_thresholds(config, model_key)
    payload = evaluate_observations(
        observations, gt, thresholds, merge_gap_seconds=args.merge_gap_seconds, source=str(obs_path),
    )
    payload["ground_truth"]["path"] = str(gt_path)
    if args.output:
        chosen = Path(args.output).expanduser()
        out_path = chosen if chosen.suffix.lower() == ".json" else chosen / "reports" / "evaluation.json"
    else:
        out_path = out_dir / "reports" / "evaluation.json"
    write_json(out_path, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    console.print(Panel(
        f"[bold]离线阈值评估[/bold]（不重新运行模型推理）\n"
        f"标注: 图片 {len(gt.images)} 个 · 视频 {len(gt.videos)} 个（{gt.rows} 行） · "
        f"合并间隔 {payload['merge_gap_seconds']}s\n观测来源: {_esc(obs_path)}",
        border_style="cyan", expand=False,
    ))
    table = Table(box=box.SIMPLE_HEAVY)
    table.add_column("阈值", justify="right", no_wrap=True)
    table.add_column("层级", no_wrap=True)
    table.add_column("TP", justify="right")
    table.add_column("FP", justify="right")
    table.add_column("TN", justify="right")
    table.add_column("FN", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")

    def _m(m: dict[str, Any], key: str) -> str:
        v = m.get(key)
        return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    for res in payload["results"]:
        rows = [("图片 (文件级)", res["images"]), ("视频 (采样帧级)", res["video_frames"]), ("视频 (时间段级)", res["video_segments"])]
        for i, (label, m) in enumerate(rows):
            table.add_row(
                f"{res['threshold']:.2f}" if i == 0 else "",
                label, str(m["tp"]), str(m["fp"]), str(m["tn"]), str(m["fn"]),
                _m(m, "precision"), _m(m, "recall"), _m(m, "f1"),
            )
    console.print(table)
    console.print("[bold]时间段级规则:[/bold] 预测命中帧按合并间隔形成时间段；与任一 GT 时间段相交即记 TP，否则 FP；未被覆盖的 GT 时间段记 FN；无预测片段的负视频记 TN。")
    console.print("[bold]采样帧级规则:[/bold] 帧时间戳落在 GT [start, end] 闭区间内视为目标出现；相似度 ≥ 阈值视为预测命中。")
    warnings = list(payload["ground_truth"].get("warnings") or [])
    for res in payload["results"]:
        warnings.extend(res.get("warnings") or [])
    for w in sorted(set(warnings)):
        console.print(f"[yellow]! {_esc(w)}[/yellow]")
    console.print("[dim]" + _esc(payload["disclaimer"]) + "[/dim]")
    console.print(f"[green]✓ 评估结果已写入:[/green] {_esc(out_path)}")
    return 0


# --------------------------------------------------------------------------- #
# clean
# --------------------------------------------------------------------------- #
def _cmd_clean(args: argparse.Namespace, console: Any) -> int:
    from .report import clean_outputs

    config = load_config(args.config)
    out_dir = Path(args.output).expanduser().resolve() if args.output else config.output_dir
    if not args.yes:
        try:
            answer = input(f"将清理 FaceReel 在 {out_dir} 下生成的报告、截图与片段（不会触碰 data/、models/ 或原始素材）。继续？[y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            console.print("已取消清理。")
            return 0
    removed = clean_outputs(out_dir, confirm=True)
    console.print(f"[green]✓ 已清理 {len(removed)} 个生成文件/目录。[/green] 输出目录保留: {_esc(out_dir)}")
    return 0


# --------------------------------------------------------------------------- #
# baidu (Open Platform OAuth + directory check)
# --------------------------------------------------------------------------- #
def _cmd_baidu(args: argparse.Namespace, console: Any) -> int:
    from rich import box
    from rich.panel import Panel
    from rich.table import Table

    from .baidu_pan import BaiduTokenStore, create_baidu_client, normalize_remote_dir

    cmd = getattr(args, "baidu_command", None)
    if cmd == "logout":
        removed = BaiduTokenStore().clear()
        console.print("[green]已删除本机保存的百度网盘令牌。[/green]" + ("" if removed else "（本机原本没有令牌）"))
        console.print("[dim]如需同时撤销授权，请在百度网盘「设置 → 账号管理 → 授权管理」中解除；本工具不会上传或记录令牌。[/dim]")
        return 0

    config = load_config(args.config)
    client = create_baidu_client(config)

    if cmd == "auth":
        redirect_uri = args.redirect_uri or client.redirect_uri
        if args.code:
            code_input = args.code
        else:
            url = client.build_authorize_url(redirect_uri=redirect_uri)
            console.print(Panel(
                "[bold]百度网盘 OAuth 授权[/bold]（一次性）\n\n"
                "1. 在浏览器中登录百度账号并点击「授权 / 允许」。\n"
                "2. 若回调地址为 oob，页面会直接显示授权码；若使用已登记的回调地址，请复制浏览器地址栏中的完整 URL（含 code=...）。\n"
                "3. 回到本终端粘贴授权码（或完整回调 URL）后回车。\n\n"
                f"[dim]redirect_uri = {_esc(redirect_uri)}\n"
                "授权码 10 分钟内有效且只能使用一次；本工具不会显示或记录 access_token / refresh_token。[/dim]",
                border_style="cyan", expand=False,
            ))
            console.print("授权 URL（如浏览器未自动打开，请手动复制到浏览器）:")
            console.print(f"[bold cyan]{_esc(url)}[/bold cyan]")
            if not args.no_open:
                try:
                    import webbrowser

                    webbrowser.open(url)
                except Exception:  # noqa: BLE001
                    pass
            if not sys.stdin.isatty():
                console.print("[red]当前不是交互式终端，无法读取授权码。请加 --code <授权码或回调URL> 重新运行。[/red]")
                return 2
            try:
                code_input = input("请粘贴授权码（或完整回调 URL）后回车: ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[yellow]已取消授权。[/yellow]")
                return 130
        info = client.exchange_code(code_input, redirect_uri=redirect_uri)
        user: dict[str, Any] = {}
        try:
            user = client.uinfo()
        except BaiduError:
            user = {}
        lines = [
            "[bold green]✓ 百度网盘授权成功[/bold green]",
            f"scope: {_esc(info.get('scope') or '—')}",
            f"access_token 有效期至: {_esc(info.get('expires_at') or '—')}（自动刷新；refresh_token 单次有效，刷新后自动轮换保存）",
            f"授权目录: {_esc(', '.join(info.get('authorized_paths') or []) or '未返回（按账号授权范围）')}",
            f"令牌文件: {_esc(info.get('token_file') or client.token_store.path)}（权限 600，位于项目之外）",
        ]
        if user:
            lines.append(
                "授权账号: " + _esc(user.get("netdisk_name") or user.get("baidu_name") or "—")
                + (f" · uk={_esc(user.get('uk'))}" if user.get("uk") is not None else "")
            )
        console.print(Panel("\n".join(lines), border_style="green", expand=False))
        console.print(f"下一步: `uv run python main.py baidu ls /` 查看目录，或 `uv run python main.py search --reference data/reference/person_001 --baidu-dir <网盘目录>`。")
        return 0

    if cmd == "status":
        summary = client.token_summary()
        user = None
        error: str | None = None
        if summary.get("authorized"):
            try:
                user = client.uinfo()
                summary = {**client.token_summary(), "verified": True}
            except BaiduError as exc:
                error = str(exc)
                summary = {**client.token_summary(), "verified": False}
        payload = {"token": summary, "user": user, "error": error}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0 if error is None and summary.get("authorized") else 5
        table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
        table.add_column("项目", style="dim", no_wrap=True)
        table.add_column("状态", overflow="fold")
        if not summary.get("authorized"):
            table.add_row("授权状态", "[red]未授权[/red]")
            table.add_row("令牌文件", _esc(summary.get("token_file", "")))
            console.print(Panel(table, title="百度网盘授权状态", border_style="yellow", expand=False))
            console.print("请先运行: [bold]uv run python main.py baidu auth[/bold]")
            return 5
        table.add_row("授权状态", "[green]已授权[/green]" if error is None else "[red]已保存令牌，但校验失败[/red]")
        table.add_row("scope", _esc(summary.get("scope") or "—"))
        table.add_row("AppID", _esc(str(summary.get("app_id") or "—")) + ("" if summary.get("app_id_matches") else "（与当前环境变量不一致）"))
        table.add_row("access_token 有效期至", _esc(str(summary.get("expires_at") or "—")) + ("（可自动刷新）" if summary.get("has_refresh_token") else "（无 refresh_token）"))
        table.add_row("授权目录", _esc(", ".join(summary.get("authorized_paths") or []) or "未返回（按账号授权范围）"))
        table.add_row("令牌文件", _esc(str(summary.get("token_file") or "")) + "（0600）")
        if user:
            table.add_row("授权账号", _esc(str(user.get("netdisk_name") or user.get("baidu_name") or "—")))
            if user.get("uk") is not None:
                table.add_row("uk", _esc(str(user.get("uk"))))
        if error:
            table.add_row("错误", _esc(error))
        console.print(Panel(table, title="百度网盘授权状态", border_style="cyan" if error is None else "red", expand=False))
        return 0 if error is None else 5

    if cmd == "ls":
        path = normalize_remote_dir(args.path)
        client.check_authorized_path(path)
        cfg = config.section("baidu")
        if args.recursive:
            listing = client.walk_media(
                path, kinds=("image", "video"),
                max_files=int(cfg["max_files"]), max_directories=int(cfg["max_directories"]),
            )
            if args.json:
                print(json.dumps({
                    "remote_dir": listing.remote_dir,
                    "directories_scanned": listing.directories_scanned,
                    "skipped_unsupported": listing.skipped_unsupported,
                    "files": [f.to_public_dict() for f in listing.files],
                    "errors": listing.errors,
                }, ensure_ascii=False, indent=2))
                return 0
            table = Table(title=f"百度网盘媒体文件（递归）: {path}", box=box.SIMPLE_HEAVY)
            table.add_column("相对路径", overflow="fold")
            table.add_column("类型", no_wrap=True)
            table.add_column("大小", justify="right", no_wrap=True)
            for f in listing.files:
                table.add_row(_esc(f.rel_path), "图片" if f.kind == "image" else "视频", f"{f.size / 1e6:.2f} MB")
            console.print(table)
            n_img = sum(1 for f in listing.files if f.kind == "image")
            n_vid = sum(1 for f in listing.files if f.kind == "video")
            console.print(f"图片 {n_img} 张 · 视频 {n_vid} 个 · 遍历 {listing.directories_scanned} 个目录（跳过其他文件 {listing.skipped_unsupported} 个）")
            for e in listing.errors:
                console.print(f"[yellow]! 子目录列举失败: {_esc(e.get('path', ''))}: {_esc(e.get('error', ''))}[/yellow]")
            return 0
        limit = max(1, min(int(args.limit or client.list_limit), 1000))
        entries = client.list_dir_page(path, start=0, limit=limit)
        if args.json:
            rows = []
            for e in entries:
                is_dir = str(e.get("isdir")) == "1"
                rows.append({
                    "name": e.get("server_filename") or e.get("filename"),
                    "path": e.get("path"),
                    "is_dir": is_dir,
                    "size": None if is_dir else e.get("size"),
                    "kind": "directory" if is_dir else (e.get("category")),
                })
            print(json.dumps({"remote_dir": path, "entries": rows}, ensure_ascii=False, indent=2))
            return 0
        table = Table(title=f"百度网盘目录: {path}", box=box.SIMPLE_HEAVY)
        table.add_column("类型", no_wrap=True)
        table.add_column("名称", overflow="fold")
        table.add_column("大小", justify="right", no_wrap=True)
        for e in entries:
            is_dir = str(e.get("isdir")) == "1"
            name = str(e.get("server_filename") or e.get("filename") or e.get("path") or "")
            kind = "目录" if is_dir else ("图片" if (e.get("category") == 3 or str(e.get("category")) == "3") else ("视频" if (e.get("category") == 1 or str(e.get("category")) == "1") else "文件"))
            size = "" if is_dir else f"{int(e.get('size') or 0) / 1e6:.2f} MB"
            table.add_row(kind, _esc(name), size)
        console.print(table)
        console.print(f"共 {len(entries)} 条（最多显示 {limit} 条；加 --recursive 递归查看支持的媒体文件，--json 输出 JSON）")
        return 0

    raise ConfigError("未知的 baidu 子命令。可用: auth / status / ls / logout")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = _console()
    handlers = {
        "doctor": _cmd_doctor,
        "search": _cmd_search,
        "benchmark": _cmd_benchmark,
        "evaluate": _cmd_evaluate,
        "clean": _cmd_clean,
        "baidu": _cmd_baidu,
        "live": _cmd_live,
    }
    try:
        return int(handlers[args.command](args, console) or 0)
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断（Ctrl+C）。原始素材未被修改；本次运行未完成，未生成完整报告。[/yellow]")
        return 130
    except FaceReelError as exc:
        return _print_exception(console, exc)
    except ValueError as exc:
        return _print_exception(console, ConfigError(str(exc)))
    except Exception as exc:  # noqa: BLE001 - last-resort friendly CLI error
        if os.environ.get("FACEREEL_DEBUG"):
            raise
        console.print(_print_exception(console, exc))
        console.print("[dim]设置环境变量 FACEREEL_DEBUG=1 可查看完整堆栈。[/dim]")
        return 1
