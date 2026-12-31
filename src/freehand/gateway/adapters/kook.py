"""KOOK Gateway WebSocket v3 + pure-stdlib REST adapter with CardMessage reply support."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable

from freehand import net
from freehand.assistant import home as assistant_home
from freehand.assistant import providers as asst_providers
from freehand.gateway.adapters.telegram import encode_multipart_formdata
from freehand.gateway.base import ReconnectLoop
from freehand.gateway.kook_card import (
    build_kook_reply_cards,
    build_plain_kmarkdown_chunks,
    extract_card_text,
)
from freehand.gateway.security import resolve_secret
from freehand.gateway.types import Attachment, InboundMessage, OutboundMessage, PlatformAdapter

MAX_MESSAGE_CHARS = 4500
DEFAULT_API_BASE = "https://www.kookapp.cn/api/v3"
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
_MAX_429_RETRIES = 2
_MAX_RETRY_WAIT_S = 5.0
_DM_CODE_CACHE_MAX = 512
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MSG_TYPE_TO_KIND: dict[int, str] = {2: "image", 3: "video", 4: "file", 8: "audio"}
_SUPPORTED_MSG_TYPES = frozenset({1, 2, 3, 4, 8, 9, 10})
_AUTH_ERROR_CODES = frozenset({401, 403, 40100, 40101, 40102, 40103})
logger = logging.getLogger(__name__)


def _load_websockets() -> Any:
    import websockets  # type: ignore[import-not-found]
    return websockets


def _parse_id_set(raw: Any) -> frozenset[str]:
    if isinstance(raw, str):
        return frozenset(p.strip() for p in raw.split(",") if p.strip())
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(str(p).strip() for p in raw if p is not None and str(p).strip())
    return frozenset()


def _redact_text(text: str, token: str = "") -> str:
    cleaned = str(text or "")
    if token:
        cleaned = cleaned.replace(token, "<redacted>")
    return asst_providers.redact_error_text(cleaned)[:240]


def _sanitize_download_name(name: str, fallback: str = "attachment") -> str:
    base = Path(str(name or fallback)).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned[:100] or fallback


def _normalize_emoji(emoji: str) -> str:
    val = (emoji or "").strip().upper()
    if val in ("THINKING", "EYES"):
        return "⏳"
    if val in ("OK", "DONE", "CHECK"):
        return "✅"
    return (emoji or "").strip() or "👀"


def _parse_msg_type(raw_type: Any) -> int | None:
    if isinstance(raw_type, bool):
        return None
    try:
        return int(raw_type)
    except (TypeError, ValueError):
        return None


def _parse_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _format_mentions_prefix(mentions: Any, text: str) -> str:
    raw_items: list[str] = []
    if isinstance(mentions, str):
        raw_items = [p.strip() for p in mentions.split(",") if p.strip()]
    elif isinstance(mentions, (list, tuple, set)):
        raw_items = [str(p).strip() for p in mentions if p is not None and str(p).strip()]
    # CLI --at accepts `id` or `id:Name`; KOOK (met) tokens take only the numeric user ID.
    ids = [uid for item in raw_items if (uid := item.split(":", 1)[0].strip())]
    if not ids:
        return text
    missing = [f"(met){uid}(met)" for uid in ids if f"(met){uid}(met)" not in text]
    if not missing:
        return text
    prefix = " ".join(missing)
    return f"{prefix} {text}" if text else prefix


def _append_resume_params(url: str, *, sn: int, session_id: str) -> str:
    parts = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    query["resume"] = "1"
    query["sn"] = str(sn)
    query["session_id"] = session_id
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _decode_ws_payload(raw: Any, *, compress: bool) -> dict[str, Any] | None:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        blob = bytes(raw)
        if compress:
            try:
                text = zlib.decompress(blob).decode("utf-8")
            except zlib.error:
                text = blob.decode("utf-8", errors="replace")
        else:
            text = blob.decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        text = raw
    else:
        return None
    if not text.strip():
        return None
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else None


def _attachment_from_dict(raw: dict[str, Any], default_kind: str = "file") -> Attachment | None:
    url = str(raw.get("url") or "").strip()
    if not url:
        return None
    raw_kind = str(raw.get("type") or default_kind).strip().lower()
    kind = raw_kind if raw_kind in ("image", "audio", "video", "file") else default_kind
    name = str(raw.get("name") or Path(urllib.parse.urlsplit(url).path).name or kind).strip()
    mime = str(raw.get("file_type") or raw.get("mime") or "").strip()
    if not mime:
        mime = mimetypes.guess_type(name)[0] or ""
    try:
        size = int(raw.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    return Attachment(kind=kind, name=name, mime=mime, url=url, size=size)


class KookApiError(RuntimeError):
    """Sanitized KOOK REST error carrying numeric API code and optional HTTP status."""

    def __init__(self, code: int | str, message: str, *, status: int = 0) -> None:
        self.code = code
        self.status = status
        self.message = message
        label = f"HTTP {status} " if status else ""
        super().__init__(f"KOOK API {label}code={code}: {message}")


def parse_kook_event(
    data: dict[str, Any],
    *,
    bot_user_id: str = "",
    self_open_ids: frozenset[str] = frozenset(),
    peer_bot_open_ids: frozenset[str] = frozenset(),
    require_mention_in_groups: bool = True,
) -> InboundMessage | None:
    """Normalize a KOOK s=0 message event payload into an InboundMessage, or None to ignore."""
    if not isinstance(data, dict):
        return None
    msg_type = _parse_msg_type(data.get("type"))
    if msg_type not in _SUPPORTED_MSG_TYPES:
        return None
    channel_type = str(data.get("channel_type") or "").strip().upper()
    if channel_type not in ("GROUP", "PERSON"):
        return None

    extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
    author = extra.get("author") if isinstance(extra.get("author"), dict) else {}
    author_id = str(data.get("author_id") or author.get("id") or "").strip()
    bid = str(bot_user_id or "").strip()
    effective_self_ids = {str(x).strip() for x in self_open_ids if str(x or "").strip()}
    if bid:
        effective_self_ids.add(bid)
    if not author_id or author_id in effective_self_ids:
        return None

    is_dm = channel_type == "PERSON"
    chat_id = f"dm:{author_id}" if is_dm else str(data.get("target_id") or "").strip()
    if not chat_id:
        return None

    is_bot = bool(author.get("bot"))
    if is_bot:
        if is_dm:
            return None
        peers = {str(x).strip() for x in peer_bot_open_ids if str(x or "").strip()} - effective_self_ids
        if author_id not in peers:
            return None

    raw_content = str(data.get("content") or "")
    text = extract_card_text(raw_content) if msg_type == 10 else raw_content
    raw_mentions = extra.get("mention") if isinstance(extra.get("mention"), list) else []
    mention_ids = {str(m).strip() for m in raw_mentions if m is not None and str(m).strip()}
    mentioned_bot = False
    if bid:
        if bid in mention_ids:
            mentioned_bot = True
        met_re = re.compile(rf"\(met\){re.escape(bid)}\(met\)")
        if met_re.search(raw_content) or met_re.search(text):
            mentioned_bot = True
            if not is_dm:
                text = met_re.sub("", text)
    if not is_dm and require_mention_in_groups and not mentioned_bot:
        return None

    attachments: list[Attachment] = []
    seen_urls: set[str] = set()
    raw_atts = extra.get("attachments")
    att_items = raw_atts if isinstance(raw_atts, list) else ([raw_atts] if isinstance(raw_atts, dict) else [])
    default_kind = _MSG_TYPE_TO_KIND.get(msg_type, "file")
    for raw_att in att_items:
        if not isinstance(raw_att, dict):
            continue
        parsed_att = _attachment_from_dict(raw_att, default_kind=default_kind)
        if parsed_att is not None and parsed_att.url and parsed_att.url not in seen_urls:
            seen_urls.add(parsed_att.url)
            attachments.append(parsed_att)
    if msg_type in _MSG_TYPE_TO_KIND:
        media_url = raw_content.strip()
        if media_url.startswith(("http://", "https://")):
            if media_url not in seen_urls:
                name = Path(urllib.parse.urlsplit(media_url).path).name or default_kind
                attachments.append(
                    Attachment(
                        kind=default_kind,
                        name=name,
                        mime=mimetypes.guess_type(name)[0] or "",
                        url=media_url,
                    )
                )
            text = ""

    text = text.strip()
    if not text and not attachments:
        return None

    quote = extra.get("quote") if isinstance(extra.get("quote"), dict) else {}
    reply_to = str(quote.get("id") or "").strip() or None
    ts_raw = _parse_float(data.get("msg_timestamp"))
    if ts_raw and ts_raw > 0:
        timestamp = ts_raw / 1000.0 if ts_raw > 10_000_000_000 else ts_raw
    else:
        timestamp = time.time()
    sender_name = str(author.get("nickname") or author.get("username") or "").strip()
    chat_name = str(extra.get("channel_name") or "").strip()
    return InboundMessage(
        platform="kook",
        chat_id=chat_id,
        sender_id=author_id,
        is_dm=is_dm,
        text=text,
        attachments=attachments,
        reply_to=reply_to,
        message_id=str(data.get("msg_id") or "").strip(),
        sender_name=sender_name,
        chat_name=chat_name,
        mentioned_bot=mentioned_bot,
        is_bot=is_bot,
        timestamp=timestamp,
        raw=data,
    )


class KookAdapter(PlatformAdapter):
    """Zero-public-IP KOOK Gateway WebSocket v3 + stdlib REST adapter."""

    platform = "kook"
    max_message_chars = MAX_MESSAGE_CHARS
    supports_edit = True
    thinking_emoji = "THINKING"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        api_base: str = DEFAULT_API_BASE,
        opener: Any = None,
        ws_factory: Any = None,
        home_root: Path | None = None,
    ) -> None:
        self.config = dict(config or {})
        self.token = resolve_secret(self.config, "bot_token", "bot_token_env")
        self.api_base = str(self.config.get("api_base") or api_base).rstrip("/")
        self.compress = bool(self.config.get("compress", True))
        self.require_mention_in_groups = bool(self.config.get("require_mention_in_groups", True))
        self.bot_user_id = str(self.config.get("bot_user_id") or "").strip()
        self.bot_username = str(self.config.get("bot_username") or "").strip()
        self.self_open_ids = _parse_id_set(self.config.get("self_open_ids"))
        peers = _parse_id_set(self.config.get("peer_bot_open_ids"))
        self_guard = self._effective_self_ids()
        self.peer_bot_open_ids = frozenset(p for p in peers if p not in self_guard)
        self._opener = opener
        self._ws_factory = ws_factory
        self._home_root = Path(home_root).expanduser() if home_root is not None else None
        self._on_message: Callable[[InboundMessage], Any] | None = None
        self._loop: ReconnectLoop | None = None
        self._ws_loop: asyncio.AbstractEventLoop | None = None
        self._ws_conn: Any = None
        self._ws_lock = threading.Lock()
        self._dm_codes: dict[str, str] = {}
        self._dm_lock = threading.Lock()
        self._sn: int | None = None
        self._session_id: str = ""
        self._force_reconnect = False
        self._static_state = "stopped"
        self._static_error: str | None = None

    def _effective_self_ids(self) -> frozenset[str]:
        ids = set(self.self_open_ids)
        if self.bot_user_id:
            ids.add(self.bot_user_id)
        return frozenset(ids)

    def _cache_dm_code(self, user_id: str, chat_code: str) -> None:
        uid = str(user_id or "").strip()
        code = str(chat_code or "").strip()
        if not uid or not code:
            return
        with self._dm_lock:
            if uid not in self._dm_codes and len(self._dm_codes) >= _DM_CODE_CACHE_MAX:
                self._dm_codes.pop(next(iter(self._dm_codes)), None)
            self._dm_codes[uid] = code

    def _resolve_target(self, chat_id: str) -> tuple[bool, dict[str, str]]:
        raw = str(chat_id or "").strip()
        if raw.startswith("chat_code:"):
            return True, {"chat_code": raw[len("chat_code:"):].strip()}
        if raw.startswith("dm:"):
            uid = raw[3:].strip()
            with self._dm_lock:
                code = self._dm_codes.get(uid, "")
            return True, ({"chat_code": code} if code else {"target_id": uid})
        with self._dm_lock:
            code = self._dm_codes.get(raw, "")
        if code:
            return True, {"chat_code": code}
        return False, {"target_id": raw}

    def _open(self, req: urllib.request.Request, timeout: float) -> Any:
        if self._opener is not None:
            return self._opener(req, timeout=timeout)
        return net.urlopen(req, timeout=timeout)

    def _retry_after_seconds(self, err: urllib.error.HTTPError, body: dict[str, Any]) -> float:
        headers = getattr(err, "headers", None)
        wait: float | None = None
        if headers is not None:
            wait = _parse_float(headers.get("Retry-After"))
            if wait is None:
                wait = _parse_float(headers.get("X-Rate-Limit-Reset"))
        if wait is None:
            for container in (body, body.get("data") if isinstance(body.get("data"), dict) else {}):
                for key in ("retry_after", "rate_limit_reset"):
                    wait = _parse_float(container.get(key))
                    if wait is not None:
                        break
                if wait is not None:
                    break
        if wait is None:
            return 1.0
        # KOOK reports X-Rate-Limit-Reset as a Unix timestamp in seconds on some endpoints.
        if wait > 1_000_000_000:
            wait = max(0.0, wait - time.time())
        return min(_MAX_RETRY_WAIT_S, max(0.0, wait))

    def _api_call(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        body_bytes: bytes | None = None,
        content_type: str | None = None,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        url = f"{self.api_base}/{path.lstrip('/')}"
        headers: dict[str, str] = {"Authorization": f"Bot {self.token}"}
        data = body_bytes
        if data is None and payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            content_type = "application/json"
        if content_type:
            headers["Content-Type"] = content_type

        for attempt in range(_MAX_429_RETRIES + 1):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with self._open(req, timeout=timeout) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as exc:
                err_raw = b""
                try:
                    err_raw = exc.read() or b""
                except Exception:  # noqa: BLE001
                    pass
                try:
                    err_body = json.loads(err_raw.decode("utf-8", errors="replace") or "{}")
                except ValueError:
                    err_body = {}
                if not isinstance(err_body, dict):
                    err_body = {}
                if exc.code == 429 and attempt < _MAX_429_RETRIES:
                    wait_s = self._retry_after_seconds(exc, err_body)
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue
                msg = _redact_text(str(err_body.get("message") or exc.reason or exc), self.token)
                code = err_body.get("code", exc.code)
                raise KookApiError(code, msg, status=exc.code) from exc

            decoded = json.loads((raw or b"{}").decode("utf-8") or "{}")
            if not isinstance(decoded, dict):
                raise KookApiError(-1, "invalid JSON envelope", status=200)
            code = decoded.get("code")
            if code not in (None, 0):
                msg = _redact_text(str(decoded.get("message") or "API error"), self.token)
                raise KookApiError(code, msg, status=200)
            return decoded

        raise KookApiError(429, "rate limit retries exhausted", status=429)

    def _fetch_me(self) -> None:
        resp = self._api_call("GET", "user/me")
        data = resp.get("data")
        if not isinstance(data, dict):
            return
        uid = str(data.get("id") or "").strip()
        if uid:
            self.bot_user_id = uid
            self_guard = self._effective_self_ids()
            self.peer_bot_open_ids = frozenset(p for p in self.peer_bot_open_ids if p not in self_guard)
        uname = str(data.get("username") or "").strip()
        if uname:
            self.bot_username = uname

    def _fetch_gateway_url(self) -> str:
        flag = "1" if self.compress else "0"
        resp = self._api_call("GET", f"gateway/index?compress={flag}")
        data = resp.get("data")
        url = str(data.get("url") or "").strip() if isinstance(data, dict) else ""
        if not url:
            raise KookApiError(-1, "gateway/index returned empty URL")
        if self._session_id and self._sn is not None:
            return _append_resume_params(url, sn=self._sn, session_id=self._session_id)
        return url

    def _media_dir(self) -> Path:
        root = self._home_root if self._home_root is not None else assistant_home._resolve_home_path()
        target = root / "tmp" / "kook-media"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

    def _download_inbound_attachments(self, msg: InboundMessage) -> None:
        for att in msg.attachments:
            url = str(att.url or "").strip()
            if not url.startswith(("http://", "https://")) or att.data is not None:
                continue
            try:
                # Omit bot Authorization header so tokens never leak to CDN or third-party hosts.
                req = urllib.request.Request(url, method="GET")
                with self._open(req, timeout=15.0) as resp:
                    blob = resp.read(MAX_DOWNLOAD_BYTES + 1)
                if not blob or len(blob) > MAX_DOWNLOAD_BYTES:
                    logger.warning("KOOK media download skipped (empty or >%d bytes)", MAX_DOWNLOAD_BYTES)
                    continue
                safe_name = _sanitize_download_name(att.name, att.kind or "file")
                digest = hashlib.sha256(blob).hexdigest()[:10]
                dest = self._media_dir() / f"{digest}-{safe_name}"
                dest.write_bytes(blob)
                att.data = blob
                att.path = str(dest)
                att.size = len(blob)
                if not att.mime:
                    att.mime = mimetypes.guess_type(safe_name)[0] or ""
            except Exception as exc:  # noqa: BLE001
                logger.warning("KOOK media download failed: %s", type(exc).__name__)

    def handle_gateway_frame(
        self,
        frame: dict[str, Any],
        set_state: Callable[[str], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Process one KOOK WS v3 signaling frame; returns control frames to send back."""
        if not isinstance(frame, dict):
            return []
        sig = _parse_msg_type(frame.get("s"))
        data = frame.get("d") if isinstance(frame.get("d"), dict) else {}

        if sig == 1:  # HELLO
            code = _parse_msg_type(data.get("code"))
            if code not in (None, 0):
                self._session_id = ""
                self._sn = None
                self._force_reconnect = True
                return []
            sid = str(data.get("session_id") or "").strip()
            if sid:
                # A new session_id after a failed resume restarts server sn sequencing from 1.
                if self._session_id and sid != self._session_id:
                    self._sn = None
                self._session_id = sid
            if set_state is not None:
                set_state("connected")
            return []

        if sig == 6:  # RESUME_ACK
            sid = str(data.get("session_id") or "").strip()
            if sid:
                self._session_id = sid
            if set_state is not None:
                set_state("connected")
            return []

        if sig == 3:  # PONG
            return []

        if sig == 4:  # RESUME
            return [{"s": 4, "sn": self._sn or 0}]

        if sig == 5:  # RECONNECT
            self._session_id = ""
            self._sn = None
            self._force_reconnect = True
            return []

        if sig == 0:  # EVENT
            raw_sn = frame.get("sn")
            if isinstance(raw_sn, int) and not isinstance(raw_sn, bool):
                if self._sn is not None and raw_sn <= self._sn:
                    return []
                self._sn = raw_sn
            if not data:
                return []
            extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
            if str(data.get("channel_type") or "").strip().upper() == "PERSON":
                author = extra.get("author") if isinstance(extra.get("author"), dict) else {}
                uid = str(data.get("author_id") or author.get("id") or "").strip()
                self._cache_dm_code(uid, str(extra.get("code") or ""))
            msg = parse_kook_event(
                data,
                bot_user_id=self.bot_user_id,
                self_open_ids=self._effective_self_ids(),
                peer_bot_open_ids=self.peer_bot_open_ids,
                require_mention_in_groups=self.require_mention_in_groups,
            )
            if msg is not None:
                if msg.attachments:
                    self._download_inbound_attachments(msg)
                if self._loop is not None:
                    self._loop.mark_event()
                if self._on_message is not None:
                    self._on_message(msg)
        return []

    def _next_heartbeat_interval(self) -> float:
        override = _parse_float(self.config.get("heartbeat_interval_s"))
        if override is not None and override > 0:
            return override
        return random.uniform(27.0, 33.0)

    async def _ws_session(self, stop_event: threading.Event, set_state: Callable[[str], None]) -> None:
        if not self.bot_user_id:
            try:
                self._fetch_me()
            except Exception as exc:  # noqa: BLE001
                logger.warning("KOOK user/me refresh skipped: %s", _redact_text(str(exc), self.token))
        ws_url = self._fetch_gateway_url()
        if self._ws_factory is not None:
            conn_ctx = self._ws_factory(ws_url)
        else:
            ws_mod = _load_websockets()
            conn_ctx = ws_mod.connect(ws_url, open_timeout=15.0, close_timeout=2.0)

        hb_task: asyncio.Task[None] | None = None
        self._force_reconnect = False
        async with conn_ctx as ws:
            with self._ws_lock:
                self._ws_conn = ws

            async def _heartbeat() -> None:
                while not stop_event.is_set():
                    await asyncio.sleep(self._next_heartbeat_interval())
                    if stop_event.is_set():
                        break
                    await ws.send(json.dumps({"s": 2, "sn": self._sn or 0}))

            try:
                while not stop_event.is_set():
                    raw = await ws.recv()
                    if not raw:
                        break
                    frame = _decode_ws_payload(raw, compress=self.compress)
                    if frame is None:
                        continue
                    sig = _parse_msg_type(frame.get("s"))
                    if sig in (1, 6) and _parse_msg_type((frame.get("d") or {}).get("code")) in (None, 0):
                        if hb_task is None or hb_task.done():
                            hb_task = asyncio.create_task(_heartbeat())
                    for reply in self.handle_gateway_frame(frame, set_state=set_state):
                        await ws.send(json.dumps(reply))
                    if self._force_reconnect:
                        break
            finally:
                if hb_task is not None:
                    hb_task.cancel()
                with self._ws_lock:
                    if self._ws_conn is ws:
                        self._ws_conn = None

    def _run_ws(self, stop_event: threading.Event, set_state: Callable[[str], None]) -> None:
        run_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(run_loop)
        with self._ws_lock:
            self._ws_loop = run_loop
        try:
            run_loop.run_until_complete(self._ws_session(stop_event, set_state))
        finally:
            pending = asyncio.all_tasks(run_loop)
            for task in pending:
                task.cancel()
            if pending:
                run_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            run_loop.close()
            with self._ws_lock:
                if self._ws_loop is run_loop:
                    self._ws_loop = None

    def start(self, on_message: Callable[[InboundMessage], Any]) -> None:
        self._on_message = on_message
        if not self.token:
            self._static_state = "error"
            self._static_error = "KOOK adapter requires bot_token."
            logger.error("ERROR: %s", self._static_error)
            return
        if self._ws_factory is None:
            try:
                _load_websockets()
            except ImportError:
                self._static_state = "error"
                self._static_error = (
                    "KOOK adapter requires optional `websockets` package "
                    "(install with `freehand-ai[channels]`)."
                )
                logger.error("ERROR: %s", self._static_error)
                return
        try:
            self._fetch_me()
        except KookApiError as exc:
            if exc.status in (401, 403) or exc.code in _AUTH_ERROR_CODES:
                self._static_state = "error"
                self._static_error = f"KOOK bot token rejected ({exc.status or exc.code})."
                logger.error("ERROR: %s", self._static_error)
                return
            logger.warning("KOOK user/me failed during start (will retry): %s", exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "KOOK user/me failed during start (will retry): %s",
                _redact_text(str(exc), self.token),
            )
        self._loop = ReconnectLoop(self.platform, self._run_ws)
        self._loop.start()

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.stop_event.set()
            with self._ws_lock:
                ws_loop = self._ws_loop
                ws_conn = self._ws_conn
            if ws_loop is not None and ws_conn is not None and not ws_loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(ws_conn.close(), ws_loop)
                except RuntimeError:
                    pass
            self._loop.stop(timeout=2.0)
        self._static_state = "stopped"

    def status(self) -> dict[str, Any]:
        snap = self._loop.status() if self._loop is not None else {
            "platform": self.platform,
            "state": self._static_state,
            "error": self._static_error,
            "started_at": None,
            "last_event_at": None,
            "reconnects": 0,
        }
        if self.bot_user_id:
            snap["bot_user_id"] = self.bot_user_id
        if self.bot_username:
            snap["bot_username"] = self.bot_username
        return snap

    def upload_asset(self, data: bytes, filename: str) -> str | None:
        """Upload binary media via multipart POST /api/v3/asset/create and return its CDN URL."""
        if not data:
            return None
        safe_name = _sanitize_download_name(filename, "asset.bin")
        mime = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        body, content_type = encode_multipart_formdata({}, {"file": (safe_name, data, mime)})
        try:
            resp = self._api_call("POST", "asset/create", body_bytes=body, content_type=content_type)
        except Exception as exc:  # noqa: BLE001
            logger.warning("KOOK asset/create failed: %s", _redact_text(str(exc), self.token))
            return None
        res_data = resp.get("data")
        url = str(res_data.get("url") or "").strip() if isinstance(res_data, dict) else ""
        return url or None

    def _send_raw(
        self,
        chat_id: str,
        msg_type: int,
        content: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        is_dm, target = self._resolve_target(chat_id)
        endpoint = "direct-message/create" if is_dm else "message/create"
        payload: dict[str, Any] = {"type": msg_type, "content": content, **target}
        if reply_to:
            payload["quote"] = str(reply_to)
        resp = self._api_call("POST", endpoint, payload)
        res_data = resp.get("data")
        if isinstance(res_data, dict) and res_data.get("msg_id"):
            return str(res_data["msg_id"])
        return None

    def _update_raw(self, chat_id: str, message_id: str, content: str) -> bool:
        is_dm, _target = self._resolve_target(chat_id)
        endpoint = "direct-message/update" if is_dm else "message/update"
        self._api_call("POST", endpoint, {"msg_id": str(message_id), "content": content})
        return True

    def _send_kmarkdown_chunks(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to: str | None = None,
    ) -> str | None:
        last_id: str | None = None
        for idx, chunk in enumerate(build_plain_kmarkdown_chunks(text, max_chars=self.max_message_chars)):
            mid = self._send_raw(chat_id, 9, chunk, reply_to=reply_to if idx == 0 else None)
            if mid:
                last_id = mid
        return last_id

    def _default_resolve_dirs(self) -> list[Path]:
        import tempfile
        from freehand import session

        dirs: list[Path] = []
        configured = self.config.get("resolve_dirs")
        if isinstance(configured, (list, tuple)):
            for entry in configured:
                if entry:
                    dirs.append(Path(str(entry)))
        try:
            ah = assistant_home.AssistantHome(self._home_root)
            for candidate in (ah.workspace_dir, ah.root):
                if candidate not in dirs:
                    dirs.append(candidate)
        except Exception:  # noqa: BLE001
            pass
        try:
            sdir = session.sessions_dir()
            if sdir not in dirs:
                dirs.append(sdir)
        except Exception:  # noqa: BLE001
            pass
        for tmp_cand in (Path(tempfile.gettempdir()), Path("/tmp")):
            if tmp_cand.exists() and tmp_cand not in dirs:
                dirs.append(tmp_cand)
        return dirs

    def send(self, message: OutboundMessage) -> str | None:
        meta = message.metadata if isinstance(message.metadata, dict) else {}
        subject = str(meta.get("subject") or "").strip()
        body = _format_mentions_prefix(meta.get("mentions"), str(message.text or ""))
        if not body and not message.attachments and not subject:
            return None
        msg_mode = str(meta.get("msg_type") or "").strip().lower()
        # Transient progress stubs use KMarkdown so edit() updates and delete() removes them cleanly.
        if message.progress or msg_mode == "text":
            full_text = f"**{subject}**\n\n{body}" if subject and body else (subject or body)
            return self._send_kmarkdown_chunks(message.chat_id, full_text, reply_to=message.reply_to)

        cards = build_kook_reply_cards(
            body,
            subject=subject,
            attachments=message.attachments,
            upload_asset=self.upload_asset,
            resolve_dirs=self._default_resolve_dirs(),
        )
        if not cards:
            return None
        last_id: str | None = None
        for idx, card_json in enumerate(cards):
            quote = message.reply_to if idx == 0 else None
            try:
                mid = self._send_raw(message.chat_id, 10, card_json, reply_to=quote)
                if mid:
                    last_id = mid
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "KOOK CardMessage send failed, falling back to KMarkdown: %s",
                    _redact_text(str(exc), self.token),
                )
                if idx == 0:
                    fallback_text = f"**{subject}**\n\n{body}" if subject and body else (subject or body)
                    return self._send_kmarkdown_chunks(
                        message.chat_id,
                        fallback_text or extract_card_text(card_json),
                        reply_to=quote,
                    ) or last_id
                fb_id = self._send_kmarkdown_chunks(
                    message.chat_id,
                    extract_card_text(card_json),
                    reply_to=None,
                )
                if fb_id:
                    last_id = fb_id
        return last_id

    def edit(self, chat_id: str, message_id: str, text: str) -> bool:
        if not message_id:
            return False
        try:
            return self._update_raw(chat_id, message_id, str(text or "")[: self.max_message_chars])
        except Exception:  # noqa: BLE001
            return False

    def delete(self, chat_id: str, message_id: str) -> bool:
        if not message_id:
            return False
        is_dm, _target = self._resolve_target(chat_id)
        endpoint = "direct-message/delete" if is_dm else "message/delete"
        try:
            self._api_call("POST", endpoint, {"msg_id": str(message_id)})
            return True
        except Exception:  # noqa: BLE001
            return False

    def react(self, chat_id: str, message_id: str, emoji: str) -> bool:
        if not message_id:
            return False
        is_dm, _target = self._resolve_target(chat_id)
        endpoint = "direct-message/add-reaction" if is_dm else "message/add-reaction"
        try:
            self._api_call("POST", endpoint, {"msg_id": str(message_id), "emoji": _normalize_emoji(emoji)})
            return True
        except Exception:  # noqa: BLE001
            return False

    def unreact(self, chat_id: str, message_id: str, emoji: str = "", reaction_id: str = "") -> bool:
        if not message_id:
            return False
        is_dm, _target = self._resolve_target(chat_id)
        endpoint = "direct-message/delete-reaction" if is_dm else "message/delete-reaction"
        try:
            self._api_call("POST", endpoint, {"msg_id": str(message_id), "emoji": _normalize_emoji(emoji)})
            return True
        except Exception:  # noqa: BLE001
            return False

__all__ = [
    "DEFAULT_API_BASE",
    "KookAdapter",
    "KookApiError",
    "MAX_MESSAGE_CHARS",
    "parse_kook_event",
]
