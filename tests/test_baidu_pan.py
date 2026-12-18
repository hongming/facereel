"""Baidu Netdisk integration tests against a local mock HTTP server.

No real Baidu network access is made: a threading HTTP server emulates the
OAuth token endpoints, xpan list/filemetas APIs, dlink downloads and uinfo.
"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

from facereel import pipeline
from facereel.baidu_pan import (
    BaiduCredentials,
    BaiduPanClient,
    BaiduTokenStore,
    normalize_remote_dir,
    parse_authorization_input,
)
from facereel.config import load_config
from facereel.errors import BaiduApiError, BaiduAuthError, BaiduError
from facereel.ffmpeg_utils import ffmpeg_status
from facereel.progress import NullProgress
from tests.conftest import BrightnessEngine, make_color_video, save_solid_image

HAS_FFMPEG = bool(ffmpeg_status()["available"])
APP_ID, APP_KEY, SECRET = "app-id-test", "app-key-test", "secret-key-test"


def endpoints_for(base: str) -> dict[str, str]:
    return {
        "authorize": base + "/oauth/2.0/authorize",
        "token": base + "/oauth/2.0/token",
        "refresh": base + "/xpan/oauth/refreshtoken",
        "list": base + "/rest/2.0/xpan/file",
        "filemetas": base + "/rest/2.0/xpan/multimedia",
        "uinfo": base + "/rest/2.0/xpan/nas",
    }


class MockBaiduState:
    def __init__(self) -> None:
        self.base_url = ""
        self.current_access = "AT1"
        self.current_refresh = "RT1"
        self.valid_access = {"AT1"}
        self.valid_refresh = {"RT1"}
        self.counter = 1
        self.listings: dict[str, list[dict]] = {}
        self.metas: dict[int, dict] = {}
        self.contents: dict[int, bytes] = {}
        self.signs: dict[str, int] = {}
        self.sign_counter = 0
        self.expire_next_api_once = False
        self.fail_download_once: set[int] = set()
        self.missing_download: set[int] = set()
        self.download_requests: list[dict] = []
        self.api_requests: list[dict] = []
        self.refresh_count = 0

    def add_subdir(self, fs_id: int, parent: str, name: str) -> str:
        path = parent.rstrip("/") + "/" + name
        self.listings.setdefault(parent, []).append({
            "fs_id": fs_id, "path": path, "server_filename": name,
            "isdir": 1, "size": 0, "category": 6,
        })
        self.listings.setdefault(path, [])
        return path

    def add_file(
        self, fs_id: int, parent: str, name: str, content: bytes, *, category: int = 6,
        reported_size: int | None = None, list_entry: bool = True,
    ) -> str:
        path = parent.rstrip("/") + "/" + name
        entry = {
            "fs_id": fs_id, "path": path, "server_filename": name, "isdir": 0,
            "size": len(content) if reported_size is None else reported_size,
            "md5": hashlib.md5(content).hexdigest(), "category": category,
        }
        if list_entry:
            self.listings.setdefault(parent, []).append(entry)
        self.metas[fs_id] = entry
        self.contents[fs_id] = content
        return path

    def make_dlink(self, fs_id: int) -> str:
        self.sign_counter += 1
        sign = f"sign{self.sign_counter}"
        self.signs[sign] = fs_id
        return f"{self.base_url}/dlink/{fs_id}?sign={sign}"


def _make_handler(state: MockBaiduState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):  # noqa: D401 - silence test server logs
            return

        def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _ua(self) -> str:
            return self.headers.get("User-Agent", "")

        def _check_api_auth(self, params: dict) -> dict | None:
            token = (params.get("access_token") or [""])[0]
            state.api_requests.append({"path": urlparse(self.path).path, "ua": self._ua(), "method": (params.get("method") or [""])[0]})
            if self._ua() != "pan.baidu.com":
                self._json({"errno": -6, "errmsg": "bad user agent"}, 200)
                return None
            if state.expire_next_api_once:
                state.expire_next_api_once = False
                state.valid_access.discard(state.current_access)
                self._json({"errno": 111, "errmsg": "token expired"})
                return None
            if token not in state.valid_access:
                self._json({"errno": 111, "errmsg": "token expired"})
                return None
            return {"token": token}

        def do_POST(self):  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            if parsed.path == "/xpan/oauth/refreshtoken":
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                except ValueError:
                    data = {}
                if data.get("client_id") != APP_KEY or data.get("client_secret") != SECRET:
                    self._json({"errno": -6, "errmsg": "auth failed"})
                    return
                rt = data.get("refresh_token")
                if rt not in state.valid_refresh:
                    self._json({"errno": 20017, "errmsg": "refresh token invalid"})
                    return
                state.valid_refresh.discard(rt)
                state.valid_access.discard(state.current_access)
                state.counter += 1
                state.current_access = f"AT{state.counter}"
                state.current_refresh = f"RT{state.counter}"
                state.valid_access.add(state.current_access)
                state.valid_refresh.add(state.current_refresh)
                state.refresh_count += 1
                self._json({
                    "errno": 0, "access_token": state.current_access,
                    "refresh_token": state.current_refresh, "expires_in": 2592000,
                    "scope": "basic,netdisk",
                })
                return
            self._json({"errno": -9, "errmsg": "not found"}, 404)

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            path = parsed.path

            if path == "/oauth/2.0/token":
                if (qs.get("grant_type") or [""])[0] != "authorization_code":
                    self._json({"error": "unsupported_grant_type"}, 400)
                    return
                if (
                    (qs.get("code") or [""])[0] != "test-code"
                    or (qs.get("client_id") or [""])[0] != APP_KEY
                    or (qs.get("client_secret") or [""])[0] != SECRET
                    or (qs.get("redirect_uri") or [""])[0] not in ("oob", "https://cb.example/cb")
                ):
                    self._json({"error": "invalid_grant", "error_description": "bad code"}, 400)
                    return
                state.current_access, state.current_refresh = "AT1", "RT1"
                state.valid_access, state.valid_refresh = {"AT1"}, {"RT1"}
                state.counter = 1
                self._json({
                    "access_token": "AT1", "refresh_token": "RT1", "expires_in": 2592000,
                    "scope": "basic,netdisk", "token_type": "bearer",
                })
                return

            if path.startswith("/dlink/"):
                fs_id = int(path.rsplit("/", 1)[-1])
                token = (qs.get("access_token") or [""])[0]
                sign = (qs.get("sign") or [""])[0]
                state.download_requests.append({"fs_id": fs_id, "ua": self._ua(), "token": token, "sign": sign, "range": self.headers.get("Range")})
                if self._ua() != "pan.baidu.com" or token not in state.valid_access or state.signs.get(sign) != fs_id:
                    self._json({"error": "forbidden"}, 403)
                    return
                if fs_id in state.missing_download:
                    self._json({"error": "not found"}, 404)
                    return
                if fs_id in state.fail_download_once:
                    state.fail_download_once.discard(fs_id)
                    self._json({"error": "expired link"}, 403)
                    return
                content = state.contents.get(fs_id)
                if content is None:
                    self._json({"error": "not found"}, 404)
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes=") and rng.endswith("-"):
                    start = int(rng[len("bytes="):-1])
                    if start >= len(content):
                        self._json({"error": "range"}, 416)
                        return
                    body = content[start:]
                    self._send(
                        206, body, "application/octet-stream",
                        {"Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}"},
                    )
                else:
                    self._send(200, content, "application/octet-stream")
                return

            if path == "/rest/2.0/xpan/nas":
                auth = self._check_api_auth(qs)
                if auth is None:
                    return
                if (qs.get("method") or [""])[0] != "uinfo":
                    self._json({"errno": 31023, "errmsg": "bad method"})
                    return
                self._json({"errno": 0, "baidu_name": "测试用户", "netdisk_name": "测试网盘", "uk": 123456, "vip_type": 0})
                return

            if path == "/rest/2.0/xpan/file":
                auth = self._check_api_auth(qs)
                if auth is None:
                    return
                method = (qs.get("method") or [""])[0]
                if method != "list":
                    self._json({"errno": 31023, "errmsg": "bad method"})
                    return
                dir_path = (qs.get("dir") or ["/"])[0]
                start = int((qs.get("start") or ["0"])[0])
                limit = int((qs.get("limit") or ["1000"])[0])
                if dir_path not in state.listings:
                    self._json({"errno": -9, "errmsg": "file does not exist"})
                    return
                entries = state.listings[dir_path]
                self._json({"errno": 0, "list": entries[start:start + limit]})
                return

            if path == "/rest/2.0/xpan/multimedia":
                auth = self._check_api_auth(qs)
                if auth is None:
                    return
                if (qs.get("method") or [""])[0] != "filemetas":
                    self._json({"errno": 31023, "errmsg": "bad method"})
                    return
                fsids = json.loads((qs.get("fsids") or ["[]"])[0])
                out = []
                for fs_id in fsids:
                    meta = state.metas.get(int(fs_id))
                    if not meta:
                        continue
                    item = dict(meta)
                    if (qs.get("dlink") or ["0"])[0] == "1":
                        item["dlink"] = state.make_dlink(int(fs_id))
                    if (qs.get("thumb") or ["0"])[0] == "1":
                        item["thumbs"] = {"icon": "https://example.invalid/icon", "url1": "https://example.invalid/t1"}
                    out.append(item)
                self._json({"errno": 0, "list": out})
                return

            self._json({"errno": -9, "errmsg": "not found"}, 404)

    return Handler


@pytest.fixture
def mock_baidu():
    state = MockBaiduState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    state.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


def make_client(mock_baidu: MockBaiduState, tmp_path: Path, **baidu_cfg):
    creds = BaiduCredentials(app_id=APP_ID, app_key=APP_KEY, secret_key=SECRET)
    cfg = {"scope": "basic,netdisk", "redirect_uri": "oob", "timeout_seconds": 5, "list_limit": 2}
    cfg.update(baidu_cfg)
    store = BaiduTokenStore(tmp_path / "baidu_token.json")
    client = BaiduPanClient(
        creds, config={"baidu": cfg}, token_store=store,
        endpoints=endpoints_for(mock_baidu.base_url), sleep=lambda _s: None,
    )
    return client


def _solid_jpeg(color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# OAuth / token store
# --------------------------------------------------------------------------- #
def test_authorize_url_and_authorization_input_parsing(mock_baidu, tmp_path):
    client = make_client(mock_baidu, tmp_path)
    url = client.build_authorize_url(state="xyz")
    parsed = urlparse(url)
    q = parse_qs(parsed.query)
    assert url.startswith(mock_baidu.base_url + "/oauth/2.0/authorize?")
    assert q["response_type"] == ["code"]
    assert q["client_id"] == [APP_KEY]
    assert q["redirect_uri"] == ["oob"]
    assert q["scope"] == ["basic,netdisk"]
    assert q["device_id"] == [APP_ID]
    assert q["state"] == ["xyz"]

    assert parse_authorization_input("  abc123  ") == "abc123"
    assert parse_authorization_input("https://cb.example/cb?code=code-9&state=xyz") == "code-9"
    assert parse_authorization_input("?code=only-query") == "only-query"
    with pytest.raises(BaiduAuthError):
        parse_authorization_input("")
    with pytest.raises(BaiduAuthError):
        parse_authorization_input("https://cb.example/cb?error=access_denied&error_description=user+denied")
    with pytest.raises(BaiduAuthError):
        parse_authorization_input("two words")


def test_exchange_code_saves_private_token_and_refresh_rotates(mock_baidu, tmp_path):
    client = make_client(mock_baidu, tmp_path)
    with pytest.raises(BaiduAuthError) as excinfo:
        client.token_summary()["authorized"] or client.list_dir("/x")
    assert "baidu auth" in str(excinfo.value)

    info = client.exchange_code("test-code")
    assert info["authorized"] is True
    assert info["has_refresh_token"] is True
    token_file = tmp_path / "baidu_token.json"
    assert token_file.is_file()
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "AT1" and saved["refresh_token"] == "RT1"
    assert saved["app_id"] == APP_ID
    # Public summaries never expose raw tokens.
    dumped = json.dumps(client.token_summary(), ensure_ascii=False)
    assert "AT1" not in dumped and "RT1" not in dumped

    assert client.uinfo()["netdisk_name"] == "测试网盘"

    # Proactive refresh: token nearly expired -> POST refresh, single-use RT rotates.
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    saved["expires_at"] = 0
    token_file.write_text(json.dumps(saved), encoding="utf-8")
    assert client.access_token() == "AT2"
    saved2 = json.loads(token_file.read_text(encoding="utf-8"))
    assert saved2["access_token"] == "AT2" and saved2["refresh_token"] == "RT2"
    assert mock_baidu.refresh_count == 1
    assert "RT1" not in mock_baidu.valid_refresh and "RT2" in mock_baidu.valid_refresh
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600


def test_expired_access_token_refreshes_once_and_retries(mock_baidu, tmp_path):
    mock_baidu.add_subdir(10, "/", "测试目录")
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    mock_baidu.expire_next_api_once = True
    entries = client.list_dir("/")
    assert [e["server_filename"] for e in entries] == ["测试目录"]
    assert mock_baidu.refresh_count == 1
    saved = json.loads((tmp_path / "baidu_token.json").read_text(encoding="utf-8"))
    assert saved["access_token"] == "AT2" and saved["refresh_token"] == "RT2"


def test_revoked_refresh_token_asks_for_reauth(mock_baidu, tmp_path):
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    token_file = tmp_path / "baidu_token.json"
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    saved["expires_at"] = 0
    token_file.write_text(json.dumps(saved), encoding="utf-8")
    mock_baidu.valid_refresh.clear()  # simulate revoked refresh token
    with pytest.raises(BaiduAuthError) as excinfo:
        client.access_token()
    assert "baidu auth" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Listing / walk
# --------------------------------------------------------------------------- #
def _seed_tree(state: MockBaiduState) -> None:
    root = state.add_subdir(1, "/", "测试目录")
    state.add_file(11, "/测试目录", "封面.JPG", b"cover", category=3)
    state.add_file(12, "/测试目录", "说明.txt", b"text", category=4)
    state.add_file(13, "/测试目录", "片段.MP4", b"video-bytes", category=1)
    sub = state.add_subdir(2, "/测试目录", "子目录")
    state.add_file(14, sub, "中文 照片.jpeg", b"photo-bytes", category=3)
    state.add_file(15, sub, "note.txt", b"n", category=4)
    state.add_file(16, sub, "trailer 1.mov", b"mov-bytes", category=1)
    deep = state.add_subdir(3, sub, "更深")
    state.add_file(17, deep, "小图.png", b"small", category=3)
    state.add_subdir(4, "/测试目录", "空目录")
    assert root == "/测试目录"


def test_walk_media_recursive_pagination_chinese_names_and_kind_filter(mock_baidu, tmp_path):
    _seed_tree(mock_baidu)
    client = make_client(mock_baidu, tmp_path, list_limit=2)
    client.exchange_code("test-code")

    listing = client.walk_media("/测试目录", kinds=("image", "video"), max_files=100, max_directories=20)
    rels = [(f.rel_path, f.kind) for f in listing.files]
    assert rels == [
        ("子目录/中文 照片.jpeg", "image"),
        ("子目录/更深/小图.png", "image"),
        ("子目录/trailer 1.mov", "video"),
        ("封面.JPG", "image"),
        ("片段.MP4", "video"),
    ] or sorted(rels) == sorted([
        ("子目录/中文 照片.jpeg", "image"),
        ("子目录/更深/小图.png", "image"),
        ("子目录/trailer 1.mov", "video"),
        ("封面.JPG", "image"),
        ("片段.MP4", "video"),
    ])
    assert {f.rel_path for f in listing.files} == {
        "封面.JPG", "片段.MP4", "子目录/中文 照片.jpeg", "子目录/trailer 1.mov", "子目录/更深/小图.png",
    }
    assert listing.directories_scanned == 4
    assert listing.skipped_unsupported == 2
    assert listing.errors == []
    # pagination with list_limit=2 really happened: the root has 4 entries.
    list_calls = [r for r in mock_baidu.api_requests if r["method"] == "list"]
    assert len(list_calls) >= 5

    images_only = client.walk_media("/测试目录", kinds=("image",), max_files=100, max_directories=20)
    assert all(f.kind == "image" for f in images_only.files)
    assert len(images_only.files) == 3
    assert images_only.skipped_other_kind == 2

    with pytest.raises(BaiduError, match="max_files"):
        client.walk_media("/测试目录", kinds=("image", "video"), max_files=2, max_directories=20)
    with pytest.raises(BaiduError, match="max_directories"):
        client.walk_media("/测试目录", kinds=("image", "video"), max_files=100, max_directories=2)
    with pytest.raises(BaiduApiError):
        client.walk_media("/不存在的目录", kinds=("image",), max_files=10, max_directories=10)
    assert normalize_remote_dir("测试目录/") == "/测试目录"
    assert normalize_remote_dir("/") == "/"
    with pytest.raises(BaiduError):
        normalize_remote_dir("/a/../b")


def test_authorized_paths_are_enforced(mock_baidu, tmp_path):
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    token_file = tmp_path / "baidu_token.json"
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    saved["authorized_paths"] = ["/我的资源/已授权"]
    token_file.write_text(json.dumps(saved), encoding="utf-8")
    client.check_authorized_path("/我的资源/已授权")
    client.check_authorized_path("/我的资源/已授权/子目录")
    with pytest.raises(BaiduAuthError, match="授权目录"):
        client.check_authorized_path("/我的资源/其他")
    with pytest.raises(BaiduAuthError, match="授权目录"):
        client.check_authorized_path("/我的资源/已授权2")


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #
def test_download_requires_ua_and_access_token_supports_range_and_retries_dlink(mock_baidu, tmp_path):
    content = b"0123456789" * 1000
    state_root = mock_baidu.add_subdir(20, "/", "下载目录")
    mock_baidu.add_file(21, state_root, "a.jpg", content, category=3)
    mock_baidu.add_file(22, state_root, "b.jpg", b"second-file", category=3)
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    listing = client.walk_media(state_root, kinds=("image",), max_files=10, max_directories=5)
    by_name = {f.name: f for f in listing.files}

    # Normal download: server verifies User-Agent pan.baidu.com + access_token + sign.
    dest = tmp_path / "cache" / "a.jpg"
    mock_baidu.fail_download_once.add(21)  # first dlink request 403 -> client refetches dlink & retries
    size = client.download_file(by_name["a.jpg"], dest)
    assert size == len(content) and dest.read_bytes() == content
    reqs = [r for r in mock_baidu.download_requests if r["fs_id"] == 21]
    assert len(reqs) >= 2
    assert all(r["ua"] == "pan.baidu.com" and r["token"] for r in reqs)
    assert len({r["sign"] for r in reqs}) >= 2  # fresh dlink after 403

    # Resuming with Range: pre-create .part with first 500 bytes, server returns 206.
    dest2 = tmp_path / "cache" / "b.jpg"
    part2 = dest2.with_name(dest2.name + ".part")
    dest2.parent.mkdir(parents=True, exist_ok=True)
    part2.write_bytes(b"second-file"[:5])
    size2 = client.download_file(by_name["b.jpg"], dest2)
    assert size2 == len(b"second-file") and dest2.read_bytes() == b"second-file"
    assert any(r["range"] == "bytes=5-" for r in mock_baidu.download_requests if r["fs_id"] == 22)

    # Size mismatch -> error that never leaks tokens / signed URLs.
    mock_baidu.add_file(23, state_root, "bad-size.jpg", b"short", category=3, reported_size=999)
    bad_listing = client.walk_media(state_root, kinds=("image",), max_files=10, max_directories=5)
    bad = next(f for f in bad_listing.files if f.name == "bad-size.jpg")
    with pytest.raises(BaiduApiError) as excinfo:
        client.download_file(bad, tmp_path / "cache" / "bad.jpg")
    msg = str(excinfo.value)
    assert "AT1" not in msg and "access_token" not in msg and "sign=" not in msg
    assert not (tmp_path / "cache" / "bad.jpg").exists()


def test_materialize_isolates_failure_and_enforces_caps(mock_baidu, tmp_path):
    root = mock_baidu.add_subdir(30, "/", "批")
    mock_baidu.add_file(31, root, "ok1.jpg", b"aaaa", category=3)
    mock_baidu.add_file(32, root, "missing.jpg", b"bbbb", category=3)
    mock_baidu.add_file(33, root, "ok2.mp4", b"cccccc", category=1)
    mock_baidu.missing_download.add(32)
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    listing = client.walk_media(root, kinds=("image", "video"), max_files=10, max_directories=5)

    # Total cap is enforced before any download starts.
    with pytest.raises(BaiduError, match="max_total"):
        client.materialize(
            listing.files, images_root=tmp_path / "i0", videos_root=tmp_path / "v0",
            progress=NullProgress(), max_file_bytes=10_000, max_total_bytes=5,
        )
    assert mock_baidu.download_requests == []

    # Per-file cap produces a failure entry, others still download.
    res = client.materialize(
        listing.files, images_root=tmp_path / "i", videos_root=tmp_path / "v",
        progress=NullProgress(), max_file_bytes=5, max_total_bytes=10_000,
    )
    assert {f.name for f in res.downloaded_files} == {"ok1.jpg"} or {f.name for f in res.downloaded_files} == {"ok1.jpg", "ok2.mp4"}
    # ok2.mp4 is 6 bytes > 5 -> skipped by per-file cap. missing.jpg fails at download.
    assert {f.name for f in res.downloaded_files} == {"ok1.jpg"}
    fail_names = {f["file"] for f in res.failures}
    assert fail_names == {"missing.jpg", "ok2.mp4"}
    assert all("stage" in f and f["stage"] == "fetch" for f in res.failures)
    assert (tmp_path / "i" / "ok1.jpg").read_bytes() == b"aaaa"
    assert res.bytes_downloaded == 4

    res2 = client.materialize(
        listing.files, images_root=tmp_path / "i2", videos_root=tmp_path / "v2",
        progress=NullProgress(), max_file_bytes=10_000, max_total_bytes=10_000,
    )
    assert {f.name for f in res2.downloaded_files} == {"ok1.jpg", "ok2.mp4"}
    assert [f["file"] for f in res2.failures] == ["missing.jpg"]
    assert (tmp_path / "v2" / "ok2.mp4").read_bytes() == b"cccccc"


def test_materialize_concurrent_workers(mock_baidu, tmp_path):
    root = mock_baidu.add_subdir(40, "/", "并发")
    sub = mock_baidu.add_subdir(41, root, "子")
    for i in range(6):
        parent = sub if i % 2 else root
        mock_baidu.add_file(400 + i, parent, f"img{i}.jpg", f"payload-{i}".encode(), category=3)
    mock_baidu.add_file(410, sub, "bad.jpg", b"never", category=3)
    mock_baidu.missing_download.add(410)
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    listing = client.walk_media(root, kinds=("image",), max_files=10, max_directories=5)
    res = client.materialize(
        listing.files, images_root=tmp_path / "ci", videos_root=tmp_path / "cv",
        progress=NullProgress(), max_file_bytes=10_000, max_total_bytes=10_000, workers=4,
    )
    assert [f.rel_path for f in res.downloaded_files] == sorted(
        f.rel_path for f in listing.files if f.name != "bad.jpg"
    )
    assert [f["file"] for f in res.failures] == ["子/bad.jpg"]
    for f in res.downloaded_files:
        assert (tmp_path / "ci" / f.rel_path).read_bytes() == f"payload-{f.name[3]}".encode()
    assert res.bytes_downloaded == sum(len(f"payload-{i}") for i in range(6))


# --------------------------------------------------------------------------- #
# Pipeline + CLI integration
# --------------------------------------------------------------------------- #
@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_pipeline_search_with_baidu_source_end_to_end(mock_baidu, tmp_path, monkeypatch):
    # Local reference (white) + remote files served by the mock Baidu API.
    ref_dir = tmp_path / "data" / "reference" / "person_001"
    save_solid_image(ref_dir / "ref.jpg", (320, 240), (255, 255, 255))
    video_path = make_color_video(
        tmp_path / "srcvideo.mp4",
        [("white", 1.0), ("black", 3.0), ("gray", 1.0)],
        audio=True, size="320x240",
    )
    root = mock_baidu.add_subdir(100, "/", "我的资源")
    scoped = mock_baidu.add_subdir(101, root, "测试")
    sub = mock_baidu.add_subdir(102, scoped, "子目录")
    mock_baidu.add_file(201, scoped, "white strong.jpg", _solid_jpeg((255, 255, 255)), category=3)
    mock_baidu.add_file(202, sub, "gray review.jpg", _solid_jpeg((128, 128, 128)), category=3)
    mock_baidu.add_file(203, sub, "black none.jpg", _solid_jpeg((0, 0, 0)), category=3)
    mock_baidu.add_file(204, scoped, "normal.mp4", video_path.read_bytes(), category=1)
    mock_baidu.add_file(205, scoped, "corrupt.jpg", b"not-an-image", category=3)
    mock_baidu.add_file(206, scoped, "fetch_fail.jpg", _solid_jpeg((255, 255, 255)), category=3)
    mock_baidu.missing_download.add(206)
    mock_baidu.add_file(207, scoped, "readme.txt", b"ignored", category=4)

    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")

    monkeypatch.setattr(
        pipeline, "create_engine",
        lambda config, load=False, progress_cb=None: BrightnessEngine(white_similarity=1.0),
    )
    cfg = load_config(None, base_dir=tmp_path)
    out_dir = tmp_path / "output"
    outcome = pipeline.run_search(
        ref_dir, baidu_dir="/我的资源/测试", config=cfg, export_clips=True,
        sample_fps=2.0, merge_gap_seconds=2.0, minimum_hits=2,
        clip_padding_before=3.0, clip_padding_after=3.0,
        output_dir=out_dir, progress=NullProgress(), baidu_client=client,
    )
    data = outcome.data
    st = data["stats"]
    run = data["run"]
    bd = run["baidu"]

    # Listing: 6 media files found (5 images + 1 video), 1 txt skipped; one download fails.
    assert bd["remote_dir"] == "/我的资源/测试"
    assert bd["files_found"] == 6 and bd["images_found"] == 5 and bd["videos_found"] == 1
    assert bd["downloaded"] == 5 and bd["download_failed"] == 1
    assert bd["cache_removed"] is True and bd["cache_kept"] is False
    assert not (out_dir / "cache" / "baidu").exists()
    assert run["input_dirs"]["images"] == "baidu:///我的资源/测试"
    assert run["input_dirs"]["videos"] == "baidu:///我的资源/测试"
    assert st["remote_source"] == "baidu"
    assert st["baidu_files_downloaded"] == 5 and st["baidu_files_failed"] == 1
    assert st["total_images"] == 4 and st["images_processed"] == 3 and st["images_failed"] == 1
    assert st["hit_images"] == 2 and st["strong_images"] == 1 and st["review_images"] == 1
    assert st["total_videos"] == 1 and st["hit_videos"] == 1 and st["candidate_segments"] == 2
    assert st["strong_segments"] == 1 and st["review_segments"] == 1
    assert st["clips_exported"] == 1
    assert st["error_count"] == 2  # corrupt.jpg decode + fetch_fail.jpg fetch

    files = {im["file"]: im for im in data["images"]}
    assert set(files) == {"white strong.jpg", "子目录/gray review.jpg"}
    assert files["white strong.jpg"]["level"] == "strong"
    assert files["子目录/gray review.jpg"]["level"] == "review"
    assert files["white strong.jpg"]["abs_path"] == "baidu:///我的资源/测试/white strong.jpg"
    assert files["子目录/gray review.jpg"]["abs_path"] == "baidu:///我的资源/测试/子目录/gray review.jpg"
    assert data["videos"][0]["file"] == "normal.mp4"
    assert data["videos"][0]["abs_path"] == "baidu:///我的资源/测试/normal.mp4"
    assert data["videos"][0]["clip_ranges"][0]["file"]

    stages = {(e["stage"], e["file"]) for e in data["errors"]}
    assert ("decode", "corrupt.jpg") in stages
    assert ("fetch", "fetch_fail.jpg") in stages

    # Outputs exist and contain no secrets / cache paths.
    rep = out_dir / "reports"
    for name in ("index.html", "results.json", "results.csv", "observations.json", "benchmark.json"):
        assert (rep / name).is_file()
    blob = (rep / "results.json").read_text(encoding="utf-8") + (rep / "observations.json").read_text(encoding="utf-8") + (rep / "index.html").read_text(encoding="utf-8")
    assert "AT1" not in blob and "RT1" not in blob and "sign=" not in blob and "access_token" not in blob
    assert str(out_dir / "cache") not in blob
    assert "baidu:///我的资源/测试" in blob
    obs = json.loads((rep / "observations.json").read_text(encoding="utf-8"))
    assert all(not str(o.get("abs_path", "")).startswith("/") for o in obs["images"])
    # Report image thumbnails/previews and clip were generated.
    assert (out_dir / files["white strong.jpg"]["preview"]).is_file()
    assert (out_dir / data["videos"][0]["clip_ranges"][0]["file"]).is_file()

    # Remote originals were not modified by us; a fresh listing still has the same files.
    assert len(mock_baidu.listings[scoped]) == 6
    assert len(mock_baidu.listings[sub]) == 2


def test_pipeline_baidu_images_only_keep_cache(mock_baidu, tmp_path, monkeypatch):
    ref_dir = tmp_path / "data" / "reference" / "person_001"
    save_solid_image(ref_dir / "ref.jpg", (320, 240), (255, 255, 255))
    root = mock_baidu.add_subdir(300, "/", "图库")
    mock_baidu.add_file(301, root, "white.jpg", _solid_jpeg((255, 255, 255)), category=3)
    mock_baidu.add_file(302, root, "video.mp4", b"not downloaded for images-only", category=1)
    client = make_client(mock_baidu, tmp_path)
    client.exchange_code("test-code")
    monkeypatch.setattr(
        pipeline, "create_engine",
        lambda config, load=False, progress_cb=None: BrightnessEngine(white_similarity=1.0),
    )
    cfg = load_config(None, base_dir=tmp_path)
    cfg.data["baidu"]["keep_cache"] = True
    out_dir = tmp_path / "output_keep"
    outcome = pipeline.run_search(
        ref_dir, baidu_dir="/图库", baidu_kind="images", config=cfg,
        output_dir=out_dir, progress=NullProgress(), baidu_client=client,
    )
    bd = outcome.data["run"]["baidu"]
    assert bd["files_found"] == 1 and bd["images_found"] == 1 and bd["videos_found"] == 0
    assert bd["cache_kept"] is True and bd["cache_removed"] is False
    assert (out_dir / "cache" / "baidu" / "images" / "white.jpg").is_file()
    assert "videos" not in outcome.data["run"]["input_dirs"]
    assert outcome.data["stats"]["total_videos"] == 0
    assert outcome.data["stats"]["hit_images"] == 1


def test_pipeline_rejects_mixing_baidu_and_local_dirs(tmp_path):
    ref_dir = tmp_path / "ref"
    save_solid_image(ref_dir / "ref.jpg", (100, 100), (255, 255, 255))
    cfg = load_config(None, base_dir=tmp_path)
    with pytest.raises(Exception) as excinfo:
        pipeline.run_search(ref_dir, images_dir=tmp_path / "images", baidu_dir="/x", config=cfg, progress=NullProgress())
    assert "不能与" in str(excinfo.value)
    with pytest.raises(Exception) as excinfo2:
        pipeline.run_search(ref_dir, config=cfg, progress=NullProgress())
    assert "至少需要" in str(excinfo2.value)


def test_baidu_cli_auth_status_ls_logout(mock_baidu, tmp_path, monkeypatch, capsys):
    from facereel import cli
    from facereel import baidu_pan

    _seed_tree(mock_baidu)
    client = make_client(mock_baidu, tmp_path)
    monkeypatch.setattr(baidu_pan, "create_baidu_client", lambda config: client)
    monkeypatch.setenv("BAIDU_PAN_TOKEN_FILE", str(tmp_path / "baidu_token.json"))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("output:\n  dir: output\n", encoding="utf-8")

    rc = cli.main(["baidu", "auth", "--config", str(cfg_path), "--code", "test-code"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "授权成功" in out and "AT1" not in out and "RT1" not in out and SECRET not in out

    rc = cli.main(["baidu", "status", "--config", str(cfg_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["token"]["authorized"] is True
    assert payload["user"]["netdisk_name"] == "测试网盘"
    assert "AT1" not in out and "RT1" not in out

    rc = cli.main(["baidu", "ls", "/测试目录", "--limit", "10", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "子目录" in out and "封面.JPG" in out

    rc = cli.main(["baidu", "ls", "/测试目录", "--recursive", "--json", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert rc == 0
    listing = json.loads(out)
    assert {f["rel_path"] for f in listing["files"]} == {
        "封面.JPG", "片段.MP4", "子目录/中文 照片.jpeg", "子目录/trailer 1.mov", "子目录/更深/小图.png",
    }
    assert "dlink" not in out and "sign=" not in out

    rc = cli.main(["baidu", "logout"])
    out = capsys.readouterr().out
    assert rc == 0 and "已删除" in out
    assert not (tmp_path / "baidu_token.json").exists()


def test_baidu_cli_auth_missing_credentials_returns_5(tmp_path, monkeypatch, capsys):
    from facereel import cli

    for key in ("BAIDU_PAN_APP_ID", "BAIDU_PAN_APP_KEY", "BAIDU_PAN_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("output:\n  dir: output\n", encoding="utf-8")
    rc = cli.main(["baidu", "status", "--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert rc == 5
    assert "缺少百度网盘开放平台凭证环境变量" in out


def test_baidu_cli_search_missing_token_returns_5(tmp_path, monkeypatch, capsys):
    from facereel import cli

    ref_dir = tmp_path / "ref"
    save_solid_image(ref_dir / "ref.jpg", (100, 100), (255, 255, 255))
    monkeypatch.setenv("BAIDU_PAN_TOKEN_FILE", str(tmp_path / "no_token.json"))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"output:\n  dir: {tmp_path / 'output'}\n", encoding="utf-8")
    rc = cli.main([
        "search", "--config", str(cfg_path), "--reference", str(ref_dir),
        "--baidu-dir", "/任意目录", "--plain",
    ])
    out = capsys.readouterr().out
    assert rc == 5
    assert "baidu auth" in out
