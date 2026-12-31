"""Offline unit tests for KookAdapter (WS v3, REST, Live Turn Card) and kook_setup."""
from __future__ import annotations

import asyncio
import io
import json
import stat
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import pytest

from freehand.gateway.adapters import kook as kook_mod
from freehand.gateway.adapters.kook import (
    DEFAULT_API_BASE,
    MAX_MESSAGE_CHARS,
    KookAdapter,
    KookApiError,
    parse_kook_event,
)
from freehand.gateway.kook_setup import (
    KOOK_DEV_PORTAL_URL,
    build_kook_invite_url,
    run_kook_guided_setup,
    verify_kook_token,
)
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import Attachment, OutboundMessage

_FAKE_TOKEN = "1/FAKE_KOOK_TOKEN_SECRET_99999"


class _FakeResp:
    def __init__(self, body: bytes | dict[str, Any], *, status: int = 200) -> None:
        self._body = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _http_error(url: str, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
    raw = json.dumps(body).encode("utf-8")
    return urllib.error.HTTPError(url, status, f"HTTP {status}", headers or {}, io.BytesIO(raw))


class _FakeWs:
    def __init__(self, frames: list[str | bytes], *, delay_end_s: float = 0.0) -> None:
        self._frames = list(frames)
        self._delay_end_s = delay_end_s
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def recv(self) -> str | bytes:
        if not self._frames:
            if self._delay_end_s > 0:
                await asyncio.sleep(self._delay_end_s)
            return ""
        item = self._frames.pop(0)
        return item

    async def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def close(self) -> None:
        self.closed = True


class _FakeWsCtx:
    def __init__(self, ws: _FakeWs) -> None:
        self._ws = ws

    async def __aenter__(self) -> _FakeWs:
        return self._ws

    async def __aexit__(self, *args: Any) -> None:
        return None


def test_parse_kook_event_dm_group_mentions_bots_quote_media_and_card():
    dm = parse_kook_event(
        {
            "channel_type": "PERSON",
            "type": 9,
            "target_id": "bot-1",
            "author_id": "user-42",
            "content": "hello dm",
            "msg_id": "m-dm-1",
            "msg_timestamp": 1_700_000_000_000,
            "extra": {"code": "code-abc", "author": {"id": "user-42", "username": "Alice", "bot": False}},
        },
        bot_user_id="bot-1",
    )
    assert dm is not None
    assert dm.is_dm is True and dm.chat_id == "dm:user-42" and dm.sender_id == "user-42"
    assert dm.text == "hello dm" and dm.sender_name == "Alice" and dm.is_bot is False

    # Self and other self_open_ids are dropped.
    assert parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 1,
            "target_id": "ch-1",
            "author_id": "bot-1",
            "content": "loop",
            "extra": {"author": {"id": "bot-1", "bot": True}},
        },
        bot_user_id="bot-1",
    ) is None
    assert parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 1,
            "target_id": "ch-1",
            "author_id": "alt-self",
            "content": "(met)bot-1(met) hi",
            "extra": {"mention": ["bot-1"], "author": {"id": "alt-self", "bot": False}},
        },
        bot_user_id="bot-1",
        self_open_ids=frozenset({"alt-self"}),
    ) is None

    # Bot DMs and un-allowlisted group bots are dropped; allowlisted peer bots pass with is_bot=True.
    assert parse_kook_event(
        {
            "channel_type": "PERSON",
            "type": 9,
            "target_id": "bot-1",
            "author_id": "peer-9",
            "content": "hi",
            "extra": {"author": {"id": "peer-9", "bot": True}},
        },
        bot_user_id="bot-1",
        peer_bot_open_ids=frozenset({"peer-9"}),
    ) is None
    assert parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 9,
            "target_id": "ch-1",
            "author_id": "stranger-bot",
            "content": "(met)bot-1(met) ping",
            "extra": {"mention": ["bot-1"], "author": {"id": "stranger-bot", "bot": True}},
        },
        bot_user_id="bot-1",
        peer_bot_open_ids=frozenset({"peer-9"}),
    ) is None
    peer_msg = parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 9,
            "target_id": "ch-1",
            "author_id": "peer-9",
            "content": "(met)bot-1(met) status check",
            "extra": {
                "mention": ["bot-1"],
                "channel_name": "ops",
                "quote": {"id": "q-100"},
                "author": {"id": "peer-9", "nickname": "PeerBot", "bot": True},
            },
        },
        bot_user_id="bot-1",
        peer_bot_open_ids=frozenset({"peer-9"}),
        require_mention_in_groups=True,
    )
    assert peer_msg is not None and peer_msg.is_bot is True and peer_msg.mentioned_bot is True
    assert peer_msg.chat_id == "ch-1" and peer_msg.chat_name == "ops"
    assert peer_msg.text == "status check" and peer_msg.reply_to == "q-100"

    # Unmentioned group message dropped when require_mention_in_groups=True.
    assert parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 1,
            "target_id": "ch-1",
            "author_id": "u-1",
            "content": "just chatting",
            "extra": {"author": {"id": "u-1"}},
        },
        bot_user_id="bot-1",
        require_mention_in_groups=True,
    ) is None

    # Image (type=2), Video (type=3), File (type=4), Audio (type=8).
    for mtype, kind, url in (
        (2, "image", "https://img.kookapp.cn/a.png"),
        (3, "video", "https://img.kookapp.cn/b.mp4"),
        (4, "file", "https://img.kookapp.cn/c.pdf"),
        (8, "audio", "https://img.kookapp.cn/d.mp3"),
    ):
        media = parse_kook_event(
            {
                "channel_type": "PERSON",
                "type": mtype,
                "target_id": "bot-1",
                "author_id": "u-2",
                "content": url,
                "extra": {"author": {"id": "u-2"}},
            },
            bot_user_id="bot-1",
        )
        assert media is not None and len(media.attachments) == 1
        assert media.attachments[0].kind == kind and media.attachments[0].url == url
        assert media.text == ""

    # CardMessage (type=10) extracts readable text.
    card_payload = json.dumps([
        {
            "type": "card",
            "modules": [
                {"type": "header", "text": {"type": "plain-text", "content": "Deploy Notice"}},
                {"type": "section", "text": {"type": "kmarkdown", "content": "(met)bot-1(met) check logs"}},
            ],
        }
    ])
    card_msg = parse_kook_event(
        {
            "channel_type": "GROUP",
            "type": 10,
            "target_id": "ch-2",
            "author_id": "u-3",
            "content": card_payload,
            "extra": {"author": {"id": "u-3"}},
        },
        bot_user_id="bot-1",
        require_mention_in_groups=True,
    )
    assert card_msg is not None and card_msg.mentioned_bot is True
    assert "Deploy Notice" in card_msg.text and "check logs" in card_msg.text


def test_ws_signals_zlib_plain_sn_dedup_resume_and_reconnect():
    seen_urls: list[str] = []
    received: list[Any] = []
    states: list[str] = []
    sockets = [
        _FakeWs([
            zlib.compress(json.dumps({"s": 1, "d": {"code": 0, "session_id": "sess-1"}}).encode("utf-8")),
            zlib.compress(json.dumps({
                "s": 0,
                "sn": 5,
                "d": {
                    "channel_type": "PERSON",
                    "type": 9,
                    "author_id": "u-1",
                    "target_id": "bot-1",
                    "content": "first",
                    "msg_id": "m1",
                    "extra": {"code": "dmcode-1", "author": {"id": "u-1"}},
                },
            }).encode("utf-8")),
            # Duplicate and stale sn must be ignored.
            json.dumps({
                "s": 0,
                "sn": 5,
                "d": {
                    "channel_type": "PERSON",
                    "type": 9,
                    "author_id": "u-1",
                    "target_id": "bot-1",
                    "content": "dup",
                    "msg_id": "m2",
                    "extra": {"author": {"id": "u-1"}},
                },
            }),
            json.dumps({
                "s": 0,
                "sn": 4,
                "d": {
                    "channel_type": "PERSON",
                    "type": 9,
                    "author_id": "u-1",
                    "target_id": "bot-1",
                    "content": "stale",
                    "msg_id": "m3",
                    "extra": {"author": {"id": "u-1"}},
                },
            }),
            json.dumps({"s": 3}),  # PONG
        ], delay_end_s=0.12),
        _FakeWs([
            json.dumps({"s": 6, "d": {"session_id": "sess-1"}}),  # RESUME_ACK
            json.dumps({"s": 4}),  # RESUME prompt
            json.dumps({"s": 5}),  # RECONNECT resets session
        ]),
    ]

    def opener(req: urllib.request.Request, timeout: float = 20.0) -> _FakeResp:
        assert req.get_header("Authorization") == f"Bot {_FAKE_TOKEN}"
        if req.full_url.endswith("/user/me"):
            return _FakeResp({"code": 0, "data": {"id": "bot-1", "username": "RayBot", "bot": True}})
        if "/gateway/index?compress=1" in req.full_url:
            return _FakeResp({"code": 0, "data": {"url": "wss://ws.kook.test/gateway?compress=1"}})
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    def ws_factory(url: str) -> _FakeWsCtx:
        seen_urls.append(url)
        return _FakeWsCtx(sockets.pop(0))

    adapter = KookAdapter(
        {"bot_token": _FAKE_TOKEN, "heartbeat_interval_s": 0.05},
        opener=opener,
        ws_factory=ws_factory,
    )
    adapter._on_message = received.append
    adapter._fetch_me()
    stop_event = __import__("threading").Event()

    first_ws = sockets[0]
    asyncio.run(adapter._ws_session(stop_event, states.append))
    assert seen_urls[0] == "wss://ws.kook.test/gateway?compress=1"
    assert states == ["connected"]
    assert len(received) == 1 and received[0].text == "first"
    assert adapter._resolve_target("dm:u-1") == (True, {"chat_code": "dmcode-1"})
    assert adapter._session_id == "sess-1" and adapter._sn == 5
    assert any(f.get("s") == 2 and f.get("sn") == 5 for f in first_ws.sent)

    # Second connection uses resume=1&sn=5&session_id=sess-1 and handles s=6/s=4/s=5.
    second_ws = sockets[0]
    asyncio.run(adapter._ws_session(stop_event, states.append))
    parsed_q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(seen_urls[1]).query))
    assert parsed_q["resume"] == "1" and parsed_q["sn"] == "5" and parsed_q["session_id"] == "sess-1"
    assert {"s": 4, "sn": 5} in second_ws.sent
    assert adapter._session_id == "" and adapter._sn is None
    assert _FAKE_TOKEN not in json.dumps(adapter.status())


def test_start_fetches_me_and_surfaces_auth_error_without_token_leak():
    def auth_fail_opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        raise _http_error(req.full_url, 401, {"code": 401, "message": f"bad token {_FAKE_TOKEN}"})

    bad = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=auth_fail_opener, ws_factory=lambda u: _FakeWsCtx(_FakeWs([])))
    bad.start(lambda m: None)
    st = bad.status()
    assert st["state"] == "error" and "401" in str(st["error"])
    assert _FAKE_TOKEN not in json.dumps(st)

    # Transient offline failure during start must not crash start().
    def offline_opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        raise urllib.error.URLError("offline")

    off = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=offline_opener, ws_factory=lambda u: _FakeWsCtx(_FakeWs([])))
    off.start(lambda m: None)
    assert off._loop is not None
    off.stop()


def test_system_btn_click_ignored_and_non_streaming_flags():
    received: list[Any] = []
    adapter = KookAdapter({"bot_token": _FAKE_TOKEN, "bot_user_id": "bot-1"})
    adapter._on_message = received.append
    assert adapter.supports_live_turn_card is False
    assert adapter.supports_edit is True
    assert not hasattr(adapter, "bind_stop_handler")

    adapter.handle_gateway_frame({
        "s": 0,
        "sn": 1,
        "d": {
            "channel_type": "PERSON",
            "type": 255,
            "target_id": "bot-1",
            "author_id": "u-7",
            "extra": {
                "type": "message_btn_click",
                "body": {"value": json.dumps({"ray_action": "stop_turn"})},
            },
        },
    })
    assert received == []


def test_inbound_media_download_falls_back_to_url_only(tmp_path: Path):
    def opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        assert req.get_header("Authorization") is None
        if "good.png" in req.full_url:
            return _FakeResp(b"\x89PNGDATA")
        raise urllib.error.URLError("cdn down")

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN, "bot_user_id": "bot-1"}, opener=opener, home_root=tmp_path)
    received: list[Any] = []
    adapter._on_message = received.append
    adapter.handle_gateway_frame({
        "s": 0,
        "sn": 1,
        "d": {
            "channel_type": "PERSON",
            "type": 2,
            "author_id": "u-1",
            "content": "https://img.kookapp.cn/good.png",
            "extra": {"author": {"id": "u-1"}},
        },
    })
    adapter.handle_gateway_frame({
        "s": 0,
        "sn": 2,
        "d": {
            "channel_type": "PERSON",
            "type": 2,
            "author_id": "u-1",
            "content": "https://img.kookapp.cn/bad.png",
            "extra": {"author": {"id": "u-1"}},
        },
    })
    assert len(received) == 2
    good_att = received[0].attachments[0]
    assert good_att.data == b"\x89PNGDATA" and good_att.path is not None
    assert str(tmp_path / "tmp" / "kook-media") in good_att.path
    assert Path(good_att.path).is_file()
    bad_att = received[1].attachments[0]
    assert bad_att.data is None and bad_att.url == "https://img.kookapp.cn/bad.png"


def test_outbound_dm_vs_channel_crud_fallback_and_multipart_upload(tmp_path: Path):
    calls: list[tuple[str, str, bytes, str]] = []
    fail_card_once = {"flag": True}

    def opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        body = req.data or b""
        ctype = req.get_header("Content-type") or ""
        calls.append((req.get_method(), req.full_url, body, ctype))
        if req.full_url.endswith("/asset/create"):
            assert ctype.startswith("multipart/form-data; boundary=")
            assert b'name="file"' in body and b"shot.png" in body
            return _FakeResp({"code": 0, "data": {"url": "https://img.kookapp.cn/uploaded.png"}})
        if req.full_url.endswith("/message/create"):
            parsed = json.loads(body.decode("utf-8"))
            if parsed["type"] == 10 and fail_card_once["flag"]:
                fail_card_once["flag"] = False
                return _FakeResp({"code": 40000, "message": "card rejected"})
            return _FakeResp({"code": 0, "data": {"msg_id": "ch-msg-1"}})
        if req.full_url.endswith("/direct-message/create"):
            return _FakeResp({"code": 0, "data": {"msg_id": "dm-msg-1"}})
        return _FakeResp({"code": 0, "data": {}})

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=opener, home_root=tmp_path)
    adapter._cache_dm_code("u-9", "dm-code-9")

    # Multipart asset upload.
    assert adapter.upload_asset(b"imgbytes", "shot.png") == "https://img.kookapp.cn/uploaded.png"

    # CardMessage rejected -> automatic KMarkdown fallback (type=9) with mentions + subject + quote.
    mid = adapter.send(
        OutboundMessage(
            chat_id="ch-10",
            text="hello world",
            reply_to="q-1",
            metadata={"subject": "Notice", "mentions": ["u-1", "u-2"]},
        )
    )
    assert mid == "ch-msg-1"
    create_calls = [(u, json.loads(b.decode())) for _m, u, b, _c in calls if u.endswith("/message/create")]
    assert create_calls[0][1]["type"] == 10 and create_calls[0][1]["quote"] == "q-1"
    assert create_calls[1][1]["type"] == 9
    assert "(met)u-1(met)" in create_calls[1][1]["content"]
    assert "Notice" in create_calls[1][1]["content"]

    # DM text mode routes to direct-message/create using cached chat_code.
    dm_mid = adapter.send(OutboundMessage(chat_id="dm:u-9", text="hi dm", metadata={"msg_type": "text"}))
    assert dm_mid == "dm-msg-1"
    dm_payload = json.loads([b for _m, u, b, _c in calls if u.endswith("/direct-message/create")][-1].decode())
    assert dm_payload["chat_code"] == "dm-code-9" and dm_payload["type"] == 9

    # edit / delete / react / unreact for DM and channel.
    assert adapter.edit("dm:u-9", "dm-msg-1", "updated") is True
    assert adapter.delete("dm:u-9", "dm-msg-1") is True
    assert adapter.react("dm:u-9", "dm-msg-1", "THINKING") is True
    assert adapter.unreact("dm:u-9", "dm-msg-1", "OK") is True
    assert adapter.edit("ch-10", "ch-msg-1", "upd") is True
    assert adapter.delete("ch-10", "ch-msg-1") is True
    assert adapter.react("ch-10", "ch-msg-1", "THINKING") is True
    assert adapter.unreact("ch-10", "ch-msg-1", "OK") is True

    urls = [u for _m, u, _b, _c in calls]
    assert f"{DEFAULT_API_BASE}/direct-message/update" in urls
    assert f"{DEFAULT_API_BASE}/direct-message/delete" in urls
    assert f"{DEFAULT_API_BASE}/direct-message/add-reaction" in urls
    assert f"{DEFAULT_API_BASE}/direct-message/delete-reaction" in urls
    assert f"{DEFAULT_API_BASE}/message/update" in urls
    assert f"{DEFAULT_API_BASE}/message/delete" in urls
    assert f"{DEFAULT_API_BASE}/message/add-reaction" in urls
    assert f"{DEFAULT_API_BASE}/message/delete-reaction" in urls
    rx_payloads = [json.loads(b.decode()) for _m, u, b, _c in calls if "reaction" in u]
    assert any(p["emoji"] == "⏳" for p in rx_payloads)
    assert any(p["emoji"] == "✅" for p in rx_payloads)
    assert adapter.max_message_chars == MAX_MESSAGE_CHARS


def test_http_429_bounded_retry(monkeypatch: pytest.MonkeyPatch):
    waits: list[float] = []
    monkeypatch.setattr(kook_mod.time, "sleep", lambda s: waits.append(s))
    attempts = {"n": 0}

    def retry_then_ok(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise _http_error(req.full_url, 429, {"code": 429, "retry_after": 0.25}, {"Retry-After": "0.2"})
        return _FakeResp({"code": 0, "data": {"msg_id": "ok-after-429"}})

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=retry_then_ok)
    assert adapter._send_raw("ch-1", 9, "hi") == "ok-after-429"
    assert attempts["n"] == 3 and waits == [0.2, 0.2]

    # Exhausting retries raises KookApiError after max 2 retries (3 total calls).
    fail_attempts = {"n": 0}

    def always_429(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        fail_attempts["n"] += 1
        raise _http_error(req.full_url, 429, {"code": 429, "retry_after": 999.0})

    adapter2 = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=always_429)
    with pytest.raises(KookApiError) as exc_info:
        adapter2._send_raw("ch-1", 9, "hi")
    assert exc_info.value.status == 429 and fail_attempts["n"] == 3


def test_progress_stub_and_rich_card_reply_with_uploads_and_overflow(tmp_path: Path):
    img = tmp_path / "chart.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nCHARTDATA")
    sent_ops: list[tuple[str, dict[str, Any]]] = []
    uploaded_files: list[bytes] = []
    counter = {"n": 0}

    def opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        if req.full_url.endswith("/asset/create"):
            raw = req.data or b""
            uploaded_files.append(raw)
            name = "chart.png" if b"chart.png" in raw else "report.txt"
            return _FakeResp({"code": 0, "data": {"url": f"https://img.kookapp.cn/{name}"}})
        payload = json.loads((req.data or b"{}").decode("utf-8"))
        if req.full_url.endswith("/create"):
            counter["n"] += 1
            sent_ops.append(("create", payload))
            return _FakeResp({"code": 0, "data": {"msg_id": f"m-{counter['n']}"}})
        if req.full_url.endswith("/update"):
            sent_ops.append(("update", payload))
            return _FakeResp({"code": 0, "data": {}})
        if req.full_url.endswith("/delete"):
            sent_ops.append(("delete", payload))
            return _FakeResp({"code": 0, "data": {}})
        raise AssertionError(req.full_url)

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=opener, home_root=tmp_path)

    # Progress stub uses plain KMarkdown (type=9) so edit() and delete() operate cleanly.
    prog_id = adapter.send(OutboundMessage(chat_id="ch-7", text="Working…", progress=True))
    assert prog_id == "m-1"
    assert sent_ops[0] == ("create", {"type": 9, "content": "Working…", "target_id": "ch-7"})
    assert adapter.edit("ch-7", prog_id, "Almost done…") is True
    assert sent_ops[1] == ("update", {"msg_id": "m-1", "content": "Almost done…"})
    assert adapter.delete("ch-7", prog_id) is True
    assert sent_ops[2] == ("delete", {"msg_id": "m-1"})

    # Default final reply sends rich CardMessage (type=10), uploads local PNG + attachment, and splits overflow.
    long_answer = f"![chart]({img})\n\n" + ("Paragraph line with details.\n\n" * 400)
    last_id = adapter.send(
        OutboundMessage(
            chat_id="ch-7",
            text=long_answer,
            attachments=[Attachment(kind="file", name="report.txt", data=b"hello")],
        )
    )
    assert last_id is not None and counter["n"] >= 3
    card_payloads = [p["content"] for op, p in sent_ops[3:] if op == "create" and p.get("type") == 10]
    assert len(card_payloads) >= 2
    assert any("https://img.kookapp.cn/chart.png" in c for c in card_payloads)
    assert any("https://img.kookapp.cn/report.txt" in c for c in card_payloads)
    assert any(b"chart.png" in b for b in uploaded_files)
    assert any(b"report.txt" in b for b in uploaded_files)


def test_hello_with_new_session_id_resets_sn_dedup():
    adapter = KookAdapter({"bot_token": _FAKE_TOKEN, "bot_user_id": "bot-1"})
    received: list[str] = []
    adapter._on_message = lambda m: received.append(m.text)

    def _event(sn: int, text: str) -> dict[str, Any]:
        return {
            "s": 0,
            "sn": sn,
            "d": {
                "channel_type": "PERSON",
                "type": 9,
                "author_id": "u-1",
                "content": text,
                "msg_id": f"m-{sn}-{text}",
                "extra": {"author": {"id": "u-1"}},
            },
        }

    adapter.handle_gateway_frame({"s": 1, "d": {"code": 0, "session_id": "sess-old"}})
    adapter.handle_gateway_frame(_event(10, "old-msg"))
    assert received == ["old-msg"] and adapter._sn == 10

    # RESUME_ACK and matching HELLO preserve sn dedup state.
    adapter.handle_gateway_frame({"s": 6, "d": {"session_id": "sess-old"}})
    adapter.handle_gateway_frame({"s": 1, "d": {"code": 0, "session_id": "sess-old"}})
    adapter.handle_gateway_frame(_event(10, "dup-after-ack"))
    assert received == ["old-msg"] and adapter._sn == 10

    # Fresh HELLO with a different session_id resets sn so sn=1 is accepted.
    adapter.handle_gateway_frame({"s": 1, "d": {"code": 0, "session_id": "sess-new"}})
    assert adapter._sn is None and adapter._session_id == "sess-new"
    adapter.handle_gateway_frame(_event(1, "fresh-msg"))
    assert received == ["old-msg", "fresh-msg"] and adapter._sn == 1


def test_overflow_card_fallback_does_not_drop_remaining_cards(monkeypatch: pytest.MonkeyPatch):
    card_calls: list[dict[str, Any]] = []
    fake_cards = [
        json.dumps([{
            "type": "card",
            "modules": [{"type": "section", "text": {"type": "kmarkdown", "content": label}}],
        }])
        for label in ("c0", "c1", "c2")
    ]
    monkeypatch.setattr(kook_mod, "build_kook_reply_cards", lambda *a, **kw: fake_cards)
    seq = {"n": 0}

    def opener(req: urllib.request.Request, timeout: float = 20.0) -> Any:
        payload = json.loads((req.data or b"{}").decode("utf-8"))
        card_calls.append(payload)
        if payload["type"] == 10 and "c1" in payload["content"]:
            return _FakeResp({"code": 40000, "message": "card 1 rejected"})
        seq["n"] += 1
        return _FakeResp({"code": 0, "data": {"msg_id": f"m-{seq['n']}"}})

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=opener)
    last_id = adapter.send(OutboundMessage(chat_id="ch-9", text="body"))
    assert last_id == "m-3"
    assert [(p["type"], "c0" in p["content"], "c1" in p["content"], "c2" in p["content"]) for p in card_calls] == [
        (10, True, False, False),
        (10, False, True, False),
        (9, False, True, False),
        (10, False, False, True),
    ]


def test_mentions_prefix_strips_display_name():
    sent: list[dict[str, Any]] = []

    def opener(req: urllib.request.Request, timeout: float = 20.0) -> _FakeResp:
        sent.append(json.loads((req.data or b"{}").decode("utf-8")))
        return _FakeResp({"code": 0, "data": {"msg_id": "m-1"}})

    adapter = KookAdapter({"bot_token": _FAKE_TOKEN}, opener=opener)
    adapter.send(
        OutboundMessage(
            chat_id="ch-1",
            text="hello",
            metadata={"msg_type": "text", "mentions": ["12345:Alice", "67890", ":Blank"]},
        )
    )
    assert sent[0]["content"] == "(met)12345(met) (met)67890(met) hello"
    assert ":Alice" not in sent[0]["content"]


def test_kook_setup_verify_invite_and_guided_wizard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert KOOK_DEV_PORTAL_URL == "https://developer.kookapp.cn/app/index"
    assert build_kook_invite_url("   ") == ""
    invite = build_kook_invite_url("app 123", permissions=2048)
    assert invite.startswith("https://www.kookapp.cn/app/oauth2/authorize?")
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(invite).query))
    assert q == {
        "id": "app 123",
        "permissions": "2048",
        "client_id": "app 123",
        "response_type": "code",
        "scope": "bot",
    }

    def good_opener(req: urllib.request.Request, timeout: float = 15.0) -> _FakeResp:
        assert req.get_header("Authorization") == f"Bot {_FAKE_TOKEN}"
        return _FakeResp({
            "code": 0,
            "data": {"id": "bot-77", "username": "RayKook", "identify_num": "1234", "bot": True},
        })

    info = verify_kook_token(_FAKE_TOKEN, opener=good_opener)
    assert info == {"ok": True, "bot_id": "bot-77", "username": "RayKook", "identify_num": "1234", "error": ""}

    # Non-bot token fails validation.
    non_bot = verify_kook_token(
        _FAKE_TOKEN,
        opener=lambda req, timeout=15.0: _FakeResp({
            "code": 0,
            "data": {"id": "u-1", "username": "Human", "bot": False},
        }),
    )
    assert non_bot["ok"] is False and "bot" in non_bot["error"].lower()

    # Guided setup with masked secret_fn + owner allowlist + invite URL + strict redaction.
    lines: list[str] = []
    res = run_kook_guided_setup(
        client_id="cid-9",
        owner_id="owner-55",
        reload_gateway=False,
        home_root=tmp_path,
        secret_fn=lambda _prompt: _FAKE_TOKEN,
        output_fn=lines.append,
        opener=good_opener,
        lang="en",
    )
    assert res["ok"] is True and res["owner_paired"] is True and res["bot_id"] == "bot-77"
    assert res["token_source"] == "config" and "cid-9" in res["invite_url"]
    assert _FAKE_TOKEN not in json.dumps(res)
    assert _FAKE_TOKEN not in "\n".join(lines)
    assert KOOK_DEV_PORTAL_URL in "\n".join(lines)
    ch_path = tmp_path / "channels.json"
    assert stat.S_IMODE(ch_path.stat().st_mode) == 0o600
    store = ChannelStore(ch_path)
    assert store.is_owner("kook", "owner-55") is True
    assert store.adapter_config("kook")["bot_token"] == _FAKE_TOKEN
    assert store.adapter_config("kook")["bot_user_id"] == "bot-77"

    # Guided setup with token_env stores env reference instead of raw token.
    monkeypatch.setenv("MY_KOOK_TOKEN", _FAKE_TOKEN)
    env_home = tmp_path / "env-home"
    env_res = run_kook_guided_setup(
        token_env="MY_KOOK_TOKEN",
        reload_gateway=False,
        home_root=env_home,
        output_fn=lambda _s: None,
        opener=good_opener,
        lang="zh",
    )
    assert env_res["ok"] is True and env_res["token_source"] == "env:MY_KOOK_TOKEN"
    assert _FAKE_TOKEN not in json.dumps(env_res)
    env_cfg = ChannelStore(env_home / "channels.json").adapter_config("kook")
    assert env_cfg.get("bot_token_env") == "MY_KOOK_TOKEN"
    assert "bot_token" not in env_cfg
