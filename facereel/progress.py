"""Progress reporting abstractions (Rich in the CLI, no-op in tests/library use)."""

from __future__ import annotations

import time
from typing import Any


class NullProgress:
    """No-op progress reporter."""

    def stage_start(self, stage: str, total: int, unit: str = "files") -> None:
        pass

    def file_start(self, index: int, total: int, rel_path: str) -> None:
        pass

    def file_progress(self, fraction: float, detail: str = "") -> None:
        pass

    def file_done(self, index: int, total: int, rel_path: str, elapsed: float) -> None:
        pass

    def stage_end(self) -> None:
        pass

    def log(self, message: str, level: str = "info") -> None:
        pass


class RichProgress(NullProgress):
    """Rich terminal progress: current file, overall progress, speed and ETA."""

    def __init__(self) -> None:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            ProgressColumn,
            Task,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )
        from rich.text import Text

        class SpeedColumn(ProgressColumn):
            def render(self, task: Task) -> Any:
                unit = task.fields.get("speed_unit")
                if not unit:
                    return Text("")
                elapsed = task.elapsed or 0.0
                speed = (task.completed / elapsed) if elapsed > 0.2 else 0.0
                return Text(f"{speed:5.2f} {unit}", style="cyan")

        self._progress = Progress(
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            SpeedColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            transient=False,
        )
        self._overall_id: Any = None
        self._file_id: Any = None
        self._file_base = ""
        self._total = 0

    def __enter__(self) -> "RichProgress":
        self._progress.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._progress.stop()

    def stage_start(self, stage: str, total: int, unit: str = "files") -> None:
        self._total = total
        if self._overall_id is not None:
            self._progress.remove_task(self._overall_id)
        if self._file_id is not None:
            self._progress.remove_task(self._file_id)
            self._file_id = None
        self._overall_id = self._progress.add_task(
            stage, total=max(1, total), speed_unit=f"{unit}/s"
        )
        if total == 0:
            self._progress.update(self._overall_id, completed=1, total=1)

    def _ensure_file_task(self) -> None:
        if self._file_id is None:
            self._file_id = self._progress.add_task("  ↳ 准备中", total=1000)

    def file_start(self, index: int, total: int, rel_path: str) -> None:
        self._ensure_file_task()
        short = rel_path if len(rel_path) <= 60 else "…" + rel_path[-59:]
        self._file_base = f"  ↳ {short}"
        self._progress.update(self._file_id, description=self._file_base, completed=0, total=1000)
        if self._overall_id is not None:
            self._progress.update(self._overall_id, completed=index)

    def file_progress(self, fraction: float, detail: str = "") -> None:
        self._ensure_file_task()
        frac = max(0.0, min(1.0, float(fraction)))
        desc = f"{self._file_base}  ·  {detail}" if detail else self._file_base
        self._progress.update(self._file_id, description=desc, completed=int(frac * 1000), total=1000)

    def file_done(self, index: int, total: int, rel_path: str, elapsed: float) -> None:
        if self._overall_id is not None:
            self._progress.update(self._overall_id, completed=index + 1)
        if self._file_id is not None:
            self._progress.update(self._file_id, completed=1000)

    def stage_end(self) -> None:
        if self._file_id is not None:
            self._progress.remove_task(self._file_id)
            self._file_id = None
        if self._overall_id is not None and self._total == 0:
            self._progress.update(self._overall_id, completed=1, total=1)

    def log(self, message: str, level: str = "info") -> None:
        style = {"info": "dim", "warn": "yellow", "error": "red", "ok": "green"}.get(level, "dim")
        self._progress.console.print(f"[{style}]{message}[/{style}]")


class SimplePrintProgress(NullProgress):
    """Minimal line-based progress fallback for non-TTY runs."""

    def __init__(self, min_interval: float = 2.0) -> None:
        self._last = 0.0
        self._min_interval = min_interval

    def log(self, message: str, level: str = "info") -> None:
        prefix = {"warn": "WARN", "error": "ERROR", "ok": "OK", "info": "INFO"}.get(level, level.upper())
        print(f"[{prefix}] {message}", flush=True)

    def file_start(self, index: int, total: int, rel_path: str) -> None:
        now = time.monotonic()
        if now - self._last >= self._min_interval or index in (0, total - 1):
            self._last = now
            print(f"[{index + 1}/{total}] {rel_path}", flush=True)
