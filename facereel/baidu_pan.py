"""Baidu Netdisk Open Platform client (OAuth + xpan API) for network media sources.

Design notes
------------
* Only the official Baidu Netdisk Open Platform is used. Files are downloaded
  read-only from the user's own authorized directories into a bounded local
  cache; face detection/recognition stay local (no cloud AI).
* Credentials come from environment variables (``BAIDU_PAN_APP_ID``,
  ``BAIDU_PAN_APP_KEY``, ``BAIDU_PAN_SECRET_KEY``, optional ``BAIDU_PAN_SIGN_KEY``).
  They are never written into config files, logs, reports, or git.
* OAuth tokens live in a 0600 JSON file outside the project
  (``~/.config/facereel/baidu_token.json`` by default, override with
  ``BAIDU_PAN_TOKEN_FILE``). Refresh tokens are single-use, so refreshing is
  serialized with a file lock and the new refresh token is always saved.
* Signed thumbnail URLs, dlink URLs and access tokens are treated as secrets:
  they are never included in error messages, reports, or observations.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence
from urllib.parse import parse_qs, quote, urlencode, urlparse

import requests

from .errors import BaiduApiError, BaiduAuthError, BaiduError
from .media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

ENV_APP_ID = "BAIDU_PAN_APP_ID"
ENV_APP_KEY = "BAIDU_PAN_APP_KEY"
ENV_SECRET_KEY = "BAIDU_PAN_SECRET_KEY"
ENV_SIGN_KEY = "BAIDU_PAN_SIGN_KEY"
ENV_TOKEN_FILE = "BAIDU_PAN_TOKEN_FILE"
ENV_REDIRECT_URI = "BAIDU_PAN_REDIRECT_URI"

DEFAULT_ENDPOINTS: dict[str, str] = {
    "authorize": "https://openapi.baidu.com/oauth/2.0/authorize",
    "token": "https://openapi.baidu.com/oauth/2.0/token",
    "refresh": "https://pan.baidu.com/xpan/oauth/refreshtoken",
    "list": "https://pan.baidu.com/rest/2.0/xpan/file",
    "filemetas": "https://pan.baidu.com/rest/2.0/xpan/multimedia",
    "uinfo": "https://pan.baidu.com/rest/2.0/xpan/nas",
}

# The download endpoint and API endpoints require this exact User-Agent family.
NETDISK_USER_AGENT = "pan.baidu.com"
OAUTH_DEFAULT_SCOPE = "basic,netdisk"
DEFAULT_TOKEN_EXPIRES_IN = 30 * 24 * 3600  # 30 days (used only if the API omits expires_in)

REFRESH_ERRNOS = {3, 111, 20016, 31045}       # access token expired / invalid -> try refresh once
REVOKED_ERRNOS = {20017}                       # refresh token revoked -> re-authorize
AUTH_FAILED_ERRNOS = {-6}                      # auth/scope failure
RATE_LIMIT_ERRNOS = {11}
ERRNO_HINTS = {
    -9: "文件或目录不存在",
    -7: "无权访问该目录（请确认目标目录在授权范围内）",
    4: "无权限访问",
    -6: "身份验证失败（请确认授权 scope 包含 netdisk）",
    31023: "参数错误",
    31034: "权限不足或接口未开通",
    31045: "令牌验证失败",
    31066: "文件不存在",
    42211: "参数错误",
    111: "access_token 已过期",
    3: "未登录或令牌已过期",
    11: "请求过于频繁，请稍后重试",
    20016: "access_token 已过期",
    20017: "授权已失效或被用户撤销",
}
FILEMETAS_BATCH = 100
DOWNLOAD_CHUNK = 256 * 1024

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-\.=+/~%:]+$")


def default_token_file() -> Path:
    override = (os.environ.get(ENV_TOKEN_FILE) or "").strip()
    if override:
        return Path(override).expanduser()
    config_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(config_home).expanduser() if config_home else (Path.home() / ".config")
    return base / "facereel" / "baidu_token.json"


def redact_url(url: str) -> str:
    """Return scheme://host/path only (never query parameters/signatures)."""
    try:
        p = urlparse(url)
        return f"{p.scheme}://{p.netloc}{p.path}"
    except Exception:  # noqa: BLE001
        return "<url>"


def _sanitize_text(text: Any, *secrets: str | None) -> str:
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), "***")
    # Redact common query parameters / tokens even if not explicitly listed.
    out = re.sub(
        r"(?i)(access_token|refresh_token|client_secret|secret_key|sign|dlink)=([^&\s\"']+)",
        r"\1=***",
        out,
    )
    return out


def _safe_exc(exc: BaseException, *secrets: str | None) -> str:
    return _sanitize_text(f"{type(exc).__name__}: {exc}", *secrets)


def _proxy_error_hint(exc: BaseException) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    if "proxy" in text:
        return (
            "。检测到网络代理设置但代理连接失败；如果代理软件未运行，请在当前终端执行 "
            "`unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY` 后重试"
        )
    return ""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class BaiduCredentials:
    app_id: str
    app_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    sign_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "BaiduCredentials":
        source = os.environ if env is None else env
        missing = [k for k in (ENV_APP_ID, ENV_APP_KEY, ENV_SECRET_KEY) if not (source.get(k) or "").strip()]
        if missing:
            raise BaiduAuthError(
                "缺少百度网盘开放平台凭证环境变量: " + ", ".join(missing) + "。\n"
                "请在 ~/.zshenv 或当前 shell 中设置（不要写入 config.yaml 或提交到 Git），然后重新打开终端。"
            )
        return cls(
            app_id=source[ENV_APP_ID].strip(),
            app_key=source[ENV_APP_KEY].strip(),
            secret_key=source[ENV_SECRET_KEY].strip(),
            sign_key=(source.get(ENV_SIGN_KEY) or "").strip() or None,
        )


class BaiduTokenStore:
    """Stores OAuth tokens in an owner-only JSON file outside the project."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_token_file()

    def load(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise BaiduAuthError(
                f"百度网盘令牌文件无法解析: {self.path}（{type(exc).__name__}）。\n"
                "请重新运行 `uv run python main.py baidu auth`。"
            ) from None
        if not isinstance(data, dict) or not isinstance(data.get("access_token"), str) or not data["access_token"]:
            raise BaiduAuthError(
                f"百度网盘令牌文件内容无效: {self.path}。请重新运行 `uv run python main.py baidu auth`。"
            )
        return data

    def save(self, data: dict[str, Any]) -> None:
        _atomic_write_json(self.path, data)

    def clear(self) -> bool:
        if self.path.exists():
            self.path.unlink()
            return True
        return False

    @contextmanager
    def lock(self, timeout: float = 60.0) -> Iterator[None]:
        """Cross-process exclusive lock (refresh tokens are single-use)."""
        lock_path = self.path.with_name(self.path.name + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(lock_path.parent, 0o700)
        except OSError:
            pass
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "r+") as fh:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise BaiduAuthError("等待百度网盘令牌刷新锁超时；请稍后重试。") from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@dataclass
class BaiduFile:
    fs_id: int
    name: str
    remote_path: str
    rel_path: str
    size: int
    kind: str  # "image" | "video"
    md5: str | None = None
    category: int | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "remote_path": self.remote_path,
            "rel_path": self.rel_path,
            "size": self.size,
            "kind": self.kind,
        }


@dataclass
class BaiduListing:
    remote_dir: str
    files: list[BaiduFile] = field(default_factory=list)
    directories_scanned: int = 0
    skipped_unsupported: int = 0
    skipped_other_kind: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BaiduFetchResult:
    downloaded_files: list[BaiduFile] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    bytes_downloaded: int = 0
    seconds: float = 0.0


class _DlinkExpired(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


def _extension_kind(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def normalize_remote_dir(path: str) -> str:
    """Normalize a Baidu Netdisk absolute directory path."""
    if not isinstance(path, str) or not path.strip():
        raise BaiduError("百度网盘目录路径不能为空。")
    text = path.strip().replace("\\", "/")
    if "\x00" in text:
        raise BaiduError("百度网盘目录路径包含非法字符。")
    if not text.startswith("/"):
        text = "/" + text
    parts: list[str] = []
    for part in text.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise BaiduError("百度网盘目录路径不能包含 '..'。")
        parts.append(part)
    return "/" + "/".join(parts)


def safe_relative_parts(rel_path: str) -> list[str]:
    """Split a remote relative path into safe local path components.

    Baidu filenames cannot contain '/', but we still defend against traversal,
    NUL bytes, empty names and over-long path components.
    """
    parts: list[str] = []
    for raw in str(rel_path).replace("\\", "/").split("/"):
        part = raw.replace("\x00", "_").strip()
        if part in ("", ".", ".."):
            continue
        if len(part.encode("utf-8")) > 200:
            suffix = Path(part).suffix[:16]
            stem = part[: max(1, 180 - len(suffix))]
            digest = hashlib.sha1(part.encode("utf-8")).hexdigest()[:8]
            part = f"{stem}_{digest}{suffix}"
        parts.append(part)
    return parts or ["unnamed"]


def parse_authorization_input(text: str) -> str:
    """Accept a raw OAuth code or a full callback URL / query string."""
    raw = (text or "").strip().strip('"\'')
    if not raw:
        raise BaiduAuthError("未提供授权码。请粘贴百度授权页面显示的授权码（或完整的回调 URL）。")
    if "code=" in raw or raw.startswith("?"):
        query = raw.split("?", 1)[1] if "?" in raw else raw.lstrip("?")
        parsed = parse_qs(query)
        if parsed.get("error"):
            desc = (parsed.get("error_description") or parsed["error"])[0]
            raise BaiduAuthError(f"百度授权未完成: {_sanitize_text(desc)}")
        code = (parsed.get("code") or [""])[0].strip()
        if code:
            return code
        raise BaiduAuthError("回调 URL 中没有 code 参数。请重新授权并复制完整地址或授权码。")
    if _SAFE_TOKEN_RE.match(raw):
        return raw
    raise BaiduAuthError("无法识别的授权码格式。请粘贴授权页面显示的授权码，或包含 code= 的完整回调 URL。")


class BaiduPanClient:
    """Official Baidu Netdisk Open Platform client (OAuth + xpan file APIs)."""

    def __init__(
        self,
        credentials: BaiduCredentials | None = None,
        *,
        config: Any | None = None,
        token_store: BaiduTokenStore | str | Path | None = None,
        endpoints: dict[str, str] | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.credentials = credentials or BaiduCredentials.from_env()
        self.token_store = (
            token_store if isinstance(token_store, BaiduTokenStore)
            else BaiduTokenStore(token_store)
        )
        cfg: dict[str, Any] = {}
        if config is not None and hasattr(config, "section"):
            try:
                cfg = dict(config.section("baidu") or {})
            except Exception:  # noqa: BLE001
                cfg = {}
        elif isinstance(config, dict):
            cfg = dict(config.get("baidu") or config)
        self.scope = str(cfg.get("scope") or OAUTH_DEFAULT_SCOPE)
        self.redirect_uri = (os.environ.get(ENV_REDIRECT_URI) or "").strip() or str(cfg.get("redirect_uri") or "oob")
        self.timeout = float(cfg.get("timeout_seconds", 60) or 60)
        self.list_limit = int(cfg.get("list_limit", 1000) or 1000)
        self.endpoints = {**DEFAULT_ENDPOINTS, **(endpoints or {})}
        # An injected session is used as-is; otherwise each worker thread gets
        # its own requests.Session (requests.Session is not thread-safe).
        self._fixed_session = session
        self._tls = threading.local()
        self._sleep = sleep
        self._lock = threading.RLock()

    def _http(self) -> requests.Session:
        if self._fixed_session is not None:
            return self._fixed_session
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            self._tls.session = sess
        return sess

    # ------------------------------------------------------------------ OAuth
    def build_authorize_url(self, *, redirect_uri: str | None = None, state: str | None = None) -> str:
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": self.credentials.app_key,
            "redirect_uri": redirect_uri or self.redirect_uri,
            "scope": self.scope,
            "device_id": self.credentials.app_id,
        }
        if state:
            params["state"] = state
        return f"{self.endpoints['authorize']}?{urlencode(params, safe=',')}"

    def _oauth_request(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        method: str = "GET",
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        secrets = (self.credentials.secret_key, self.credentials.app_key)
        headers = {"User-Agent": NETDISK_USER_AGENT, "Accept": "application/json"}
        try:
            if method.upper() == "POST":
                resp = self._http().post(url, json=json_body, headers=headers, timeout=self.timeout)
            else:
                resp = self._http().get(url, params=params, headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BaiduApiError(
                f"无法连接百度网盘授权服务（{redact_url(url)}）: {_safe_exc(exc, *secrets)}{_proxy_error_hint(exc)}"
            ) from None
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise BaiduAuthError(f"百度网盘授权服务返回异常响应（HTTP {resp.status_code}，{redact_url(url)}）。")
        if data.get("error"):
            desc = data.get("error_description") or data.get("error")
            raise BaiduAuthError(f"百度网盘 OAuth 失败: {_sanitize_text(desc, *secrets)}")
        errno = data.get("errno")
        if errno not in (None, 0, "0"):
            code = _to_int(errno, -1)
            hint = ERRNO_HINTS.get(code, "")
            msg = _sanitize_text(data.get("errmsg") or data.get("error_msg") or "", *secrets)
            if code in REVOKED_ERRNOS or code in AUTH_FAILED_ERRNOS:
                raise BaiduAuthError(
                    f"百度网盘授权已失效（errno={code}{' ' + hint if hint else ''}）。"
                    "请重新运行 `uv run python main.py baidu auth` 完成授权。"
                )
            raise BaiduAuthError(f"百度网盘 OAuth 请求失败（errno={code}{' ' + hint if hint else ''}）{': ' + msg if msg else ''}")
        if resp.status_code >= 400:
            raise BaiduAuthError(f"百度网盘 OAuth 请求失败（HTTP {resp.status_code}，{redact_url(url)}）。")
        return data

    def exchange_code(self, code_or_url: str, *, redirect_uri: str | None = None) -> dict[str, Any]:
        code = parse_authorization_input(code_or_url)
        data = self._oauth_request(
            self.endpoints["token"],
            params={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": self.credentials.app_key,
                "client_secret": self.credentials.secret_key,
                "redirect_uri": redirect_uri or self.redirect_uri,
            },
        )
        record = self._token_record_from_response(data, previous=None)
        self.token_store.save(record)
        return self._public_token_info(record)

    def _token_record_from_response(
        self, data: dict[str, Any], *, previous: dict[str, Any] | None
    ) -> dict[str, Any]:
        access = data.get("access_token")
        if not isinstance(access, str) or not access:
            raise BaiduAuthError("百度网盘授权响应缺少 access_token；请重新运行 `uv run python main.py baidu auth`。")
        try:
            expires_in = int(data.get("expires_in") or DEFAULT_TOKEN_EXPIRES_IN)
        except (TypeError, ValueError):
            expires_in = DEFAULT_TOKEN_EXPIRES_IN
        now = time.time()
        refresh = data.get("refresh_token") or (previous or {}).get("refresh_token")
        auth_paths = data.get("authorized_paths")
        if auth_paths is None and previous is not None:
            auth_paths = previous.get("authorized_paths")
        if auth_paths is not None and not isinstance(auth_paths, list):
            auth_paths = [auth_paths]
        record: dict[str, Any] = {
            "app_id": self.credentials.app_id,
            "access_token": access,
            "refresh_token": refresh,
            "token_type": data.get("token_type", "bearer"),
            "scope": data.get("scope") or (previous or {}).get("scope") or self.scope,
            "expires_in": expires_in,
            "obtained_at": now,
            "updated_at": now,
            "expires_at": now + expires_in,
        }
        if auth_paths:
            record["authorized_paths"] = [str(p) for p in auth_paths]
        return record

    def _not_authorized_error(self) -> BaiduAuthError:
        return BaiduAuthError(
            "尚未完成百度网盘授权（或令牌已失效）。\n"
            "请先运行: uv run python main.py baidu auth\n"
            f"令牌文件位置: {self.token_store.path}"
        )

    def _public_token_info(self, record: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        expires_at = float(record.get("expires_at") or 0)
        return {
            "authorized": True,
            "app_id": record.get("app_id"),
            "scope": record.get("scope"),
            "has_refresh_token": bool(record.get("refresh_token")),
            "expires_at": _iso_time(expires_at) if expires_at else None,
            "expires_in_seconds": int(max(0, expires_at - now)) if expires_at else None,
            "authorized_paths": list(record.get("authorized_paths") or []),
            "token_file": str(self.token_store.path),
        }

    def token_summary(self) -> dict[str, Any]:
        record = self.token_store.load()
        if record is None:
            return {
                "authorized": False,
                "token_file": str(self.token_store.path),
                "message": "尚未授权，请运行 `uv run python main.py baidu auth`",
            }
        info = self._public_token_info(record)
        info["authorized"] = bool(
            record.get("access_token") and (record.get("app_id") in (None, self.credentials.app_id))
        )
        info["app_id_matches"] = record.get("app_id") in (None, self.credentials.app_id)
        if float(record.get("expires_at") or 0) <= time.time():
            info["access_token_expired"] = True
        else:
            info["access_token_expired"] = False
        return info

    def logout(self) -> bool:
        return self.token_store.clear()

    # ---------------------------------------------------------- token refresh
    @staticmethod
    def _usable(record: dict[str, Any] | None, margin: float = 120.0) -> bool:
        return bool(
            record
            and record.get("access_token")
            and float(record.get("expires_at") or 0) > time.time() + margin
        )

    def _refresh_locked(self, rec: dict[str, Any], failed_token: str | None) -> dict[str, Any]:
        # Called while holding the cross-process token lock.
        if failed_token:
            if rec.get("access_token") and rec["access_token"] != failed_token and self._usable(rec):
                return rec  # another process already refreshed
        else:
            if self._usable(rec, margin=3600.0):
                return rec
        refresh_token = rec.get("refresh_token")
        if not refresh_token:
            raise BaiduAuthError(
                "百度网盘 access_token 需要刷新，但本地没有 refresh_token。\n"
                "请重新运行 `uv run python main.py baidu auth` 完成授权。"
            )
        data = self._oauth_request(
            self.endpoints["refresh"],
            method="POST",
            json_body={
                "client_id": self.credentials.app_key,
                "client_secret": self.credentials.secret_key,
                "refresh_token": refresh_token,
            },
        )
        if isinstance(data.get("data"), dict) and not data.get("access_token"):
            data = {**data, **data["data"]}
        record = self._token_record_from_response(data, previous=rec)
        self.token_store.save(record)
        return record

    def _token_record(self, *, force_refresh: bool = False, failed_token: str | None = None) -> dict[str, Any]:
        with self._lock:
            rec = self.token_store.load()
            if rec is None:
                raise self._not_authorized_error()
            if rec.get("app_id") and rec.get("app_id") != self.credentials.app_id:
                raise BaiduAuthError(
                    "本地百度网盘令牌属于其他应用（AppID 不一致）。请重新运行 `uv run python main.py baidu auth`。"
                )
            need_refresh = (
                force_refresh
                or not rec.get("access_token")
                or float(rec.get("expires_at") or 0) - time.time() <= 3600.0
            )
            if not need_refresh:
                return rec
            with self.token_store.lock():
                # Re-load inside the lock: another process may have refreshed.
                fresh = self.token_store.load()
                if fresh is None:
                    raise self._not_authorized_error()
                return self._refresh_locked(fresh, failed_token if force_refresh else None)

    def access_token(self) -> str:
        return str(self._token_record()["access_token"])

    def check_authorized_path(self, remote_dir: str) -> None:
        rec = self._token_record()
        allowed = [str(p) for p in (rec.get("authorized_paths") or []) if p]
        if not allowed:
            return
        target = normalize_remote_dir(remote_dir)
        for base in allowed:
            b = normalize_remote_dir(base)
            if b == "/" or target == b or target.startswith(b.rstrip("/") + "/"):
                return
        raise BaiduAuthError(
            f"目标目录 {target} 不在授权目录范围内。\n"
            f"当前令牌授权的目录: {', '.join(allowed)}\n"
            "请把 --baidu-dir 指向上述授权目录内，或重新运行 `uv run python main.py baidu auth` 并授权目标目录。"
        )

    # --------------------------------------------------------------- xpan API
    def _errno_error(self, code: int, errmsg: Any, url: str) -> BaiduError:
        hint = ERRNO_HINTS.get(code, "")
        msg = _sanitize_text(errmsg or "", self.credentials.secret_key)
        detail = f"errno={code}" + (f" {hint}" if hint else "") + (f" ({msg})" if msg else "")
        if code in REVOKED_ERRNOS or code in AUTH_FAILED_ERRNOS:
            return BaiduAuthError(
                f"百度网盘授权无效或无权限: {detail}。"
                "请确认授权 scope 包含 netdisk，或重新运行 `uv run python main.py baidu auth`。"
            )
        if code in (-7, 4, 31034):
            return BaiduApiError(
                f"百度网盘拒绝访问: {detail}。请确认目标目录在该应用的授权范围内（开放平台控制台 / 授权目录）。"
            )
        return BaiduApiError(f"百度网盘 API 错误: {detail}（{redact_url(url)}）")

    def _api_get(self, url: str, params: dict[str, Any], *, max_attempts: int = 4) -> dict[str, Any]:
        token = self.access_token()
        allow_refresh = True
        last_error = ""
        for attempt in range(1, max_attempts + 1):
            req_params = dict(params)
            req_params["access_token"] = token
            headers = {"User-Agent": NETDISK_USER_AGENT, "Accept": "application/json"}
            try:
                resp = self._http().get(url, params=req_params, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = f"网络错误（{_safe_exc(exc, token, self.credentials.secret_key)}）"
                if attempt < max_attempts:
                    self._sleep(min(1.0 * attempt, 4.0))
                    continue
                raise BaiduApiError(
                    f"无法连接百度网盘 API（{redact_url(url)}）: {last_error}{_proxy_error_hint(exc)}"
                ) from None

            try:
                data = resp.json()
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get("error"):
                desc = _sanitize_text(data.get("error_description") or data.get("error"), token, self.credentials.secret_key)
                raise BaiduAuthError(f"百度网盘 API 授权失败: {desc}")

            if isinstance(data, dict):
                errno = data.get("errno")
                if errno not in (None, 0, "0"):
                    code = _to_int(errno, -1)
                    if code in REFRESH_ERRNOS and allow_refresh:
                        token = str(self._token_record(force_refresh=True, failed_token=token)["access_token"])
                        allow_refresh = False
                        continue
                    if code in RATE_LIMIT_ERRNOS and attempt < max_attempts:
                        self._sleep(min(2.0 * attempt, 6.0))
                        continue
                    raise self._errno_error(code, data.get("errmsg") or data.get("error_msg"), url)

            if resp.status_code == 401 and allow_refresh:
                token = str(self._token_record(force_refresh=True, failed_token=token)["access_token"])
                allow_refresh = False
                continue
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < max_attempts:
                self._sleep(min(2.0 * attempt, 6.0))
                continue
            if resp.status_code >= 400:
                raise BaiduApiError(f"百度网盘 API 返回 HTTP {resp.status_code}（{redact_url(url)}）")
            if not isinstance(data, dict):
                raise BaiduApiError(f"百度网盘 API 返回了非 JSON 响应（{redact_url(url)}）")
            return data
        # All attempts exhausted (e.g. repeated rate-limit responses).
        raise BaiduApiError(f"百度网盘 API 请求多次重试仍失败（{redact_url(url)}）: {last_error}")

    def uinfo(self) -> dict[str, Any]:
        data = self._api_get(self.endpoints["uinfo"], {"method": "uinfo"})
        keys = ("baidu_name", "netdisk_name", "uk", "vip_type")
        return {k: data.get(k) for k in keys if k in data}

    def list_dir_page(self, remote_dir: str, *, start: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        page_limit = max(1, min(int(limit or self.list_limit), 1000))
        data = self._api_get(
            self.endpoints["list"],
            {
                "method": "list",
                "dir": remote_dir,
                "start": int(start),
                "limit": page_limit,
                "web": 1,
                "order": "name",
                "desc": 0,
            },
        )
        items = data.get("list")
        if items is None:
            items = []
        if not isinstance(items, list):
            raise BaiduApiError(f"百度网盘目录列表响应格式异常（{remote_dir}）。")
        return [it for it in items if isinstance(it, dict)]

    def list_dir(self, remote_dir: str, *, max_items: int = 100000) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        start = 0
        while True:
            page = self.list_dir_page(remote_dir, start=start, limit=self.list_limit)
            items.extend(page)
            if len(page) < self.list_limit:
                break
            start += len(page)
            if len(items) >= max_items:
                break
        return items

    def walk_media(
        self,
        remote_dir: str,
        *,
        kinds: Iterable[str] = ("image", "video"),
        max_files: int = 1000,
        max_directories: int = 200,
    ) -> BaiduListing:
        """Recursively list supported media files below an authorized directory.

        Directory listing is manual (``method=list`` has no recursion parameter):
        breadth-first pages through each folder. Sub-directory access errors are
        recorded in ``errors`` and do not abort the walk; failure to list the
        root directory raises.
        """
        root = normalize_remote_dir(remote_dir)
        self.check_authorized_path(root)
        allowed_kinds = set(kinds)
        listing = BaiduListing(remote_dir=root)
        queue: list[str] = [root]
        visited: set[str] = set()
        seen_rel: set[str] = set()
        root_prefix = "" if root == "/" else root.rstrip("/") + "/"

        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            if len(visited) > max_directories:
                raise BaiduError(
                    f"百度网盘目录数量超过上限 max_directories={max_directories}（已遍历 {len(visited)} 个目录）。\n"
                    "请缩小 --baidu-dir 范围，或调大 config.yaml 中 baidu.max_directories。"
                )
            try:
                entries = self.list_dir(current)
            except BaiduAuthError:
                raise
            except BaiduApiError as exc:
                if current == root:
                    raise
                listing.errors.append({"stage": "list", "path": current, "error": str(exc)})
                continue
            listing.directories_scanned += 1
            for entry in entries:
                is_dir = _to_int(entry.get("isdir"), 0) == 1
                entry_path = str(entry.get("path") or "")
                name = str(entry.get("server_filename") or entry.get("filename") or (entry_path.rsplit("/", 1)[-1] if entry_path else ""))
                if is_dir:
                    dir_path = normalize_remote_dir(entry_path or (current.rstrip("/") + "/" + name))
                    if dir_path not in visited:
                        queue.append(dir_path)
                    continue
                if not entry_path and name:
                    entry_path = (current.rstrip("/") + "/" + name) if current != "/" else "/" + name
                if entry_path == root:  # defensive: the root itself
                    continue
                kind = _extension_kind(name or entry_path)
                if kind is None:
                    listing.skipped_unsupported += 1
                    continue
                if kind not in allowed_kinds:
                    listing.skipped_other_kind += 1
                    continue
                if entry_path.startswith(root_prefix):
                    rel = entry_path[len(root_prefix):]
                else:
                    rel = f"{name}_{entry.get('fs_id')}" if name else str(entry.get("fs_id"))
                rel_parts = safe_relative_parts(rel)
                rel_clean = "/".join(rel_parts)
                if rel_clean in seen_rel:
                    rel_clean = "/".join(rel_parts[:-1] + [_with_suffix_digest(rel_parts[-1], str(entry.get("fs_id")))])
                seen_rel.add(rel_clean)
                try:
                    fs_id = int(entry.get("fs_id"))
                except (TypeError, ValueError):
                    listing.skipped_unsupported += 1
                    continue
                category_raw = entry.get("category")
                category = _to_int(category_raw, -1) if category_raw is not None else None
                listing.files.append(
                    BaiduFile(
                        fs_id=fs_id,
                        name=name or rel_clean,
                        remote_path=entry_path,
                        rel_path=rel_clean,
                        size=max(0, _to_int(entry.get("size"), 0)),
                        kind=kind,
                        md5=(str(entry["md5"]) if entry.get("md5") else None),
                        category=category if category is not None and category >= 0 else None,
                    )
                )
                if len(listing.files) > max_files:
                    raise BaiduError(
                        f"目录内支持的媒体文件超过上限 max_files={max_files}（已发现 {len(listing.files)} 个）。\n"
                        "请缩小 --baidu-dir 范围，或调大 config.yaml 中 baidu.max_files。"
                    )
        listing.files.sort(key=lambda f: (f.rel_path.casefold(), f.fs_id))
        return listing

    def filemetas(self, fs_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        result: dict[int, dict[str, Any]] = {}
        ids = [int(x) for x in fs_ids]
        for offset in range(0, len(ids), FILEMETAS_BATCH):
            chunk = ids[offset: offset + FILEMETAS_BATCH]
            data = self._api_get(
                self.endpoints["filemetas"],
                {
                    "method": "filemetas",
                    "fsids": json.dumps(chunk, separators=(",", ":")),
                    "dlink": 1,
                    "thumb": 0,
                    "extra": 0,
                },
            )
            items = data.get("list")
            if items is None:
                items = data.get("info") or []
            if not isinstance(items, list):
                raise BaiduApiError("百度网盘 filemetas 响应格式异常。")
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    result[int(item.get("fs_id"))] = item
                except (TypeError, ValueError):
                    continue
        return result

    # -------------------------------------------------------------- downloads
    @staticmethod
    def _download_url(dlink: str, access_token: str) -> str:
        if not dlink:
            raise BaiduApiError("下载链接为空。")
        existing = parse_qs(urlparse(dlink).query)
        if "access_token" in existing:
            return dlink
        sep = "&" if "?" in dlink else "?"
        return f"{dlink}{sep}access_token={quote(access_token, safe='')}"

    def download_file(
        self,
        item: BaiduFile,
        dest: str | Path,
        *,
        meta: dict[str, Any] | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        max_attempts: int = 4,
    ) -> int:
        """Download one remote file to ``dest`` (via .part + atomic rename).

        Verifies the final size, resumes with HTTP Range when supported, and
        refreshes an expired dlink/access token on 401/403. Error messages never
        include signed URLs or tokens.
        """
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part = dest_path.with_name(dest_path.name + ".part")
        expected_size = int(item.size or 0)
        meta = dict(meta or {})
        if meta.get("dlink"):
            dlink = str(meta["dlink"])
        else:
            fetched = self.filemetas([item.fs_id]).get(item.fs_id)
            if not fetched or not fetched.get("dlink"):
                raise BaiduApiError("百度网盘未返回该文件的下载链接（可能无权限、文件已变化或接口受限）。")
            dlink = str(fetched["dlink"])
            if not expected_size:
                expected_size = max(0, _to_int(fetched.get("size"), 0))

        last_error: str = ""
        for attempt in range(1, max_attempts + 1):
            token = self.access_token()
            offset = part.stat().st_size if part.is_file() else 0
            if expected_size and offset > expected_size:
                part.unlink(missing_ok=True)
                offset = 0
            if expected_size and offset == expected_size and expected_size > 0:
                os.replace(part, dest_path)
                return expected_size
            headers = {"User-Agent": NETDISK_USER_AGENT}
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            url = self._download_url(dlink, token)
            try:
                with self._http().get(
                    url, headers=headers, stream=True, allow_redirects=True,
                    timeout=(min(15.0, self.timeout), self.timeout),
                ) as resp:
                    if resp.status_code in (401, 403):
                        raise _DlinkExpired(resp.status_code)
                    if resp.status_code == 416 and offset > 0:
                        part.unlink(missing_ok=True)
                        raise BaiduApiError("下载续传位置无效（HTTP 416），将重试。")
                    resp.raise_for_status()
                    if offset > 0 and resp.status_code == 206:
                        mode, done = "ab", offset
                        total = expected_size
                        if not total:
                            cr = resp.headers.get("content-range", "")
                            tail = cr.rsplit("/", 1)[-1] if "/" in cr else ""
                            total = int(tail) if tail.isdigit() else 0
                    else:
                        mode, done = "wb", 0
                        cl = resp.headers.get("content-length")
                        total = expected_size or (int(cl) if cl and cl.isdigit() else 0)
                        if offset > 0:
                            offset = 0  # server ignored Range: restart cleanly
                    if progress_cb:
                        progress_cb(done, total)
                    with open(part, mode) as fh:
                        for piece in resp.iter_content(chunk_size=DOWNLOAD_CHUNK):
                            if not piece:
                                continue
                            fh.write(piece)
                            done += len(piece)
                            if progress_cb:
                                progress_cb(done, total)
                    final_size = part.stat().st_size
                    if expected_size and final_size != expected_size:
                        part.unlink(missing_ok=True)
                        raise BaiduApiError(f"下载文件大小不一致: {final_size}/{expected_size} 字节")
                    os.replace(part, dest_path)
                    return final_size
            except _DlinkExpired as exc:
                last_error = f"下载链接失效或无权访问（HTTP {exc.status}）"
                if attempt < max_attempts:
                    # dlink is short-lived; fetch a fresh one for this file.
                    try:
                        fetched = self.filemetas([item.fs_id]).get(item.fs_id) or {}
                        if fetched.get("dlink"):
                            dlink = str(fetched["dlink"])
                    except BaiduError:
                        pass
                    self._sleep(min(1.5 * attempt, 4.0))
                    continue
                break
            except requests.RequestException as exc:
                # Never include str(exc): HTTPError messages contain the signed dlink URL.
                status = getattr(getattr(exc, "response", None), "status_code", None)
                last_error = f"下载网络中断（{type(exc).__name__}" + (f", HTTP {status}" if status else "") + "）"
                if attempt < max_attempts:
                    self._sleep(min(1.5 * attempt, 4.0))
                    continue
                break
            except BaiduError as exc:
                last_error = str(exc)
                if attempt < max_attempts and ("416" in last_error or "大小不一致" in last_error):
                    self._sleep(min(1.0 * attempt, 3.0))
                    continue
                break
            except OSError as exc:
                last_error = f"写入本地缓存失败（{type(exc).__name__}: {exc}）"
                break
        raise BaiduApiError(f"下载失败: {item.rel_path}: {_sanitize_text(last_error, self.credentials.secret_key)}")

    def materialize(
        self,
        files: Sequence[BaiduFile],
        *,
        images_root: str | Path,
        videos_root: str | Path,
        progress: Any | None = None,
        max_file_bytes: int = 4 * 1024 ** 3,
        max_total_bytes: int = 10 * 1024 ** 3,
        workers: int = 1,
    ) -> BaiduFetchResult:
        """Download remote files into cache dirs mirroring their relative paths.

        Per-file failures are recorded in ``failures`` and never abort the rest.
        The total size cap is enforced before any download starts.
        """
        started = time.perf_counter()
        result = BaiduFetchResult()
        images_root = Path(images_root).resolve()
        videos_root = Path(videos_root).resolve()
        images_root.mkdir(parents=True, exist_ok=True)
        videos_root.mkdir(parents=True, exist_ok=True)
        selected: list[BaiduFile] = []
        for f in files:
            if f.size and f.size > max_file_bytes:
                result.failures.append({
                    "file": f.rel_path,
                    "media_type": f.kind,
                    "stage": "fetch",
                    "error": f"文件大小 {f.size / 1024 ** 3:.2f} GB 超过单文件上限 {max_file_bytes / 1024 ** 3:.2f} GB（config.yaml: baidu.max_file_gb）",
                })
            else:
                selected.append(f)
        known_total = sum(int(f.size or 0) for f in selected)
        if known_total > max_total_bytes:
            raise BaiduError(
                f"待下载文件总大小超过上限 baidu.max_total_gb={max_total_bytes / 1024 ** 3:g} GB"
                f"（已知合计 {known_total / 1024 ** 3:.2f} GB，共 {len(selected)} 个文件）。\n"
                "请缩小 --baidu-dir 范围，或调大 config.yaml 中 baidu.max_total_gb。"
            )

        # Batch-resolve dlinks (<=100 fs_ids per request); failures are isolated per batch.
        meta_map: dict[int, dict[str, Any]] = {}
        batch_errors: dict[int, str] = {}
        for offset in range(0, len(selected), FILEMETAS_BATCH):
            batch = selected[offset: offset + FILEMETAS_BATCH]
            try:
                meta_map.update(self.filemetas([f.fs_id for f in batch]))
            except BaiduAuthError:
                raise
            except BaiduError as exc:
                for f in batch:
                    batch_errors[f.fs_id] = str(exc)
        # Anything still missing gets an individual attempt later (or stays failed).

        total_files = len(selected)
        workers = max(1, min(int(workers or 1), 8))
        if progress is not None:
            progress.stage_start("百度网盘下载", total_files, unit="files")

        def _dest_for(f: BaiduFile) -> tuple[Path, str | None]:
            root = images_root if f.kind == "image" else videos_root
            dest = root.joinpath(*safe_relative_parts(f.rel_path))
            try:
                dest.resolve().relative_to(root)
            except ValueError:
                return dest, "不安全的相对路径，已跳过。"
            return dest, None

        if workers > 1 and total_files > 1:
            # Concurrent downloads: Baidu throttles a single connection, while a
            # few parallel streams multiply throughput. Progress is aggregated.
            prog_lock = threading.Lock()
            state_ui = {"completed": 0, "bytes": 0, "last": 0.0}
            per_file_done: dict[int, int] = {}
            denom_bytes = known_total

            def _on_bytes(fs_id: int, done: int, total: int) -> None:
                if progress is None:
                    return
                with prog_lock:
                    prev = per_file_done.get(fs_id, 0)
                    if done > prev:
                        state_ui["bytes"] += done - prev
                        per_file_done[fs_id] = done
                    now = time.monotonic()
                    if now - state_ui["last"] < 0.3 and done < (total or 1):
                        return
                    state_ui["last"] = now
                    frac = min(1.0, state_ui["bytes"] / denom_bytes) if denom_bytes else 0.0
                    detail = f"{state_ui['bytes'] / 1e6:.1f}"
                    if denom_bytes:
                        detail += f"/{denom_bytes / 1e6:.1f}"
                    detail += f" MB · 已完成 {state_ui['completed']}/{total_files} 个"
                    progress.file_progress(frac, detail)

            def _run_one(f: BaiduFile) -> tuple[BaiduFile, int, str | None, float]:
                t_file = time.perf_counter()
                if f.fs_id in batch_errors:
                    return f, 0, batch_errors[f.fs_id], time.perf_counter() - t_file
                dest, unsafe = _dest_for(f)
                if unsafe:
                    return f, 0, unsafe, time.perf_counter() - t_file
                try:
                    size = self.download_file(
                        f, dest, meta=meta_map.get(f.fs_id),
                        progress_cb=(lambda done, total, _fid=f.fs_id: _on_bytes(_fid, done, total)) if progress is not None else None,
                    )
                    return f, int(size), None, time.perf_counter() - t_file
                except BaiduAuthError:
                    raise
                except BaiduError as exc:
                    return f, 0, str(exc), time.perf_counter() - t_file
                except Exception as exc:  # isolate unexpected per-file errors
                    return f, 0, _sanitize_text(f"{type(exc).__name__}: {exc}", self.credentials.secret_key), time.perf_counter() - t_file

            if progress is not None:
                progress.file_start(0, total_files, f"并发下载（{workers} 线程）")
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fr-baidu")
            try:
                futures = [executor.submit(_run_one, f) for f in selected]
                for fut in as_completed(futures):
                    f, size, error, elapsed = fut.result()
                    with prog_lock:
                        state_ui["completed"] += 1
                        if error is None:
                            result.downloaded_files.append(f)
                            result.bytes_downloaded += int(size)
                        else:
                            result.failures.append({
                                "file": f.rel_path, "media_type": f.kind, "stage": "fetch", "error": error,
                            })
                            if progress is not None:
                                progress.log(f"百度网盘下载失败: {f.rel_path}: {error}", "warn")
                        if progress is not None:
                            progress.file_done(state_ui["completed"] - 1, total_files, f.rel_path, elapsed)
                            if state_ui["completed"] < total_files:
                                frac = min(1.0, state_ui["bytes"] / denom_bytes) if denom_bytes else 0.0
                                detail = f"{state_ui['bytes'] / 1e6:.1f}"
                                if denom_bytes:
                                    detail += f"/{denom_bytes / 1e6:.1f}"
                                detail += f" MB · 已完成 {state_ui['completed']}/{total_files} 个"
                                progress.file_progress(frac, detail)
            except BaseException:
                for fut in futures:
                    fut.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                if progress is not None:
                    progress.stage_end()
                raise
            else:
                executor.shutdown(wait=True)
            result.downloaded_files.sort(key=lambda f: f.rel_path.casefold())
            result.failures.sort(key=lambda item: str(item.get("file", "")))
        else:
            try:
                for idx, f in enumerate(selected):
                    if progress is not None:
                        progress.file_start(idx, total_files, f.rel_path)
                    t_file = time.perf_counter()
                    if f.fs_id in batch_errors:
                        error = batch_errors[f.fs_id]
                        result.failures.append({
                            "file": f.rel_path, "media_type": f.kind, "stage": "fetch", "error": error,
                        })
                        if progress is not None:
                            progress.file_done(idx, total_files, f.rel_path, time.perf_counter() - t_file)
                            progress.log(f"百度网盘下载失败: {f.rel_path}: {error}", "warn")
                        continue
                    dest, unsafe = _dest_for(f)
                    if unsafe:
                        result.failures.append({
                            "file": f.rel_path, "media_type": f.kind, "stage": "fetch", "error": unsafe,
                        })
                        if progress is not None:
                            progress.file_done(idx, total_files, f.rel_path, time.perf_counter() - t_file)
                        continue
                    last_emit = {"t": 0.0}

                    def _on_bytes_seq(done: int, total: int) -> None:
                        if progress is None:
                            return
                        now = time.monotonic()
                        if now - last_emit["t"] < 0.2 and (total == 0 or done < total):
                            return
                        last_emit["t"] = now
                        frac = (done / total) if total else 0.0
                        progress.file_progress(
                            frac,
                            f"{done / 1e6:.1f}/{total / 1e6:.1f} MB" if total else f"{done / 1e6:.1f} MB",
                        )

                    try:
                        size = self.download_file(
                            f, dest, meta=meta_map.get(f.fs_id), progress_cb=_on_bytes_seq if progress is not None else None,
                        )
                        result.downloaded_files.append(f)
                        result.bytes_downloaded += int(size)
                    except BaiduAuthError:
                        raise
                    except BaiduError as exc:
                        result.failures.append({
                            "file": f.rel_path, "media_type": f.kind, "stage": "fetch", "error": str(exc),
                        })
                        if progress is not None:
                            progress.log(f"百度网盘下载失败: {f.rel_path}: {exc}", "warn")
                    if progress is not None:
                        progress.file_done(idx, total_files, f.rel_path, time.perf_counter() - t_file)
            finally:
                if progress is not None:
                    progress.stage_end()
        if workers > 1 and total_files > 1 and progress is not None:
            progress.stage_end()
        result.seconds = time.perf_counter() - started
        return result


def _to_int(value: Any, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError):
        return default


def _with_suffix_digest(name: str, extra: str) -> str:
    p = Path(name)
    digest = hashlib.sha1((name + extra).encode("utf-8")).hexdigest()[:8]
    return f"{p.stem}_{digest}{p.suffix}" if p.suffix else f"{name}_{digest}"


def _iso_time(epoch: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def create_baidu_client(config: Any | None = None) -> BaiduPanClient:
    """Factory used by the pipeline/CLI (overridable in tests)."""
    return BaiduPanClient(config=config)
