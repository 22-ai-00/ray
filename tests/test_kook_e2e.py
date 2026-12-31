"""End-to-end offline tests for KOOK wired through GatewayManager, CLI, setup wizard, and secret cards."""
from __future__ import annotations

import asyncio
import io
import json
import stat
import threading
from pathlib import Path
from typing import Any

from fake_providers import FakeChat
from freehand import cli, server, session
from freehand.assistant import auth_wizard
from freehand.assistant import home as assistant_home
from freehand.gateway import feishu_card, kook_setup
from freehand.gateway.adapters.kook import KookAdapter
from freehand.gateway.manager import GatewayManager, KNOWN_PLATFORMS
from freehand.gateway.security import ChannelStore
from repl_driver import wait_until

FAKE_KOOK_TOKEN = "kook-e2e-demo-token-9f8e7d"


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self, _n: int = -1) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


class _RecordingKookOpener:
    """In-memory fake for KOOK API v3 endpoints."""

    def __init__(self, *, bot_id: str = "bot-100", username: str = "RayBot") -> None:
        self.calls: list[dict[str, Any]] = []
        self.bot_id = bot_id
        self.username = username
        self._seq = 0
        self._lock = threading.Lock()

    def __call__(self, req: Any, timeout: float = 15.0) -> _FakeHttpResponse:
        del timeout
        url = str(req.full_url)
        method = str(req.get_method())
        body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
        with self._lock:
            self._seq += 1
            msg_id = f"kmsg-{self._seq}"
            self.calls.append({"method": method, "url": url, "body": body, "msg_id": msg_id})
        if "/user/me" in url:
            return _FakeHttpResponse({
                "code": 0,
                "data": {"id": self.bot_id, "username": self.username, "identify_num": "0001", "bot": True},
            })
        if "gateway/index" in url:
            return _FakeHttpResponse({"code": 0, "data": {"url": "wss://fake.kook.local/gateway"}})
        if "direct-message/create" in url or "message/create" in url:
            return _FakeHttpResponse({"code": 0, "data": {"msg_id": msg_id}})
        if "direct-message/update" in url or "message/update" in url:
            return _FakeHttpResponse({"code": 0, "data": {}})
        return _FakeHttpResponse({"code": 0, "data": {}})

    def endpoint_calls(self, suffix: str) -> list[dict[str, Any]]:
        with self._lock:
            return [c for c in self.calls if c["url"].endswith(suffix)]


def _parse_cards(call: dict[str, Any]) -> list[dict[str, Any]]:
    return json.loads(call["body"]["content"])


def _dm_frame(sn: int, author_id: str, text: str, *, msg_id: str, chat_code: str = "code-dm-1") -> dict[str, Any]:
    return {
        "s": 0,
        "sn": sn,
        "d": {
            "channel_type": "PERSON",
            "type": 9,
            "target_id": "bot-100",
            "author_id": author_id,
            "content": text,
            "msg_id": msg_id,
            "msg_timestamp": 1_900_000_000_000,
            "extra": {
                "type": 9,
                "code": chat_code,
                "author": {"id": author_id, "username": "Owner", "bot": False},
            },
        },
    }


def _group_frame(
    sn: int,
    channel_id: str,
    author_id: str,
    text: str,
    *,
    msg_id: str,
    username: str = "Member",
    is_bot: bool = False,
    mention_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "s": 0,
        "sn": sn,
        "d": {
            "channel_type": "GROUP",
            "type": 9,
            "target_id": channel_id,
            "author_id": author_id,
            "content": text,
            "msg_id": msg_id,
            "msg_timestamp": 1_900_000_000_000,
            "extra": {
                "type": 9,
                "mention": mention_ids or [],
                "author": {"id": author_id, "username": username, "bot": is_bot},
            },
        },
    }


class _IdleWs:
    """In-memory WS stub that holds open cleanly until close() is called."""

    def __init__(self) -> None:
        self._closed = asyncio.Event()

    async def __aenter__(self) -> _IdleWs:
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False

    async def recv(self) -> str:
        await self._closed.wait()
        return ""

    async def send(self, _data: str) -> None:
        return

    async def close(self) -> None:
        self._closed.set()


def _setup_hub_and_kook(
    tmp_path: Path,
    srv: FakeChat,
    *,
    adapter_cfg: dict[str, Any] | None = None,
    progress_interval_s: float = 3.0,
):
    httpd, hub = server.make_server(tmp_path, 0, persistent=True, start_gateway=False)
    session.save_setting("provider", "openai-chat")
    session.save_setting("model", "mock-chat")
    session.save_setting("api_base", srv.url)

    store = ChannelStore(tmp_path / "channels.json")
    cfg = {
        "enabled": True,
        "bot_token": FAKE_KOOK_TOKEN,
        "bot_user_id": "bot-100",
        "bot_username": "RayBot",
        "require_mention_in_groups": True,
        **(adapter_cfg or {}),
    }
    store.set_adapter_config("kook", cfg)
    opener = _RecordingKookOpener()
    adapter = KookAdapter(cfg, opener=opener, ws_factory=lambda _url: _IdleWs(), home_root=tmp_path)
    gw = GatewayManager(
        hub,
        store=store,
        adapters={"kook": adapter},
        debounce_s=0.0,
        progress_interval_s=progress_interval_s,
    )
    gw.start()
    return httpd, hub, store, opener, adapter, gw


def test_kook_e2e_pairing_reactions_progress_stub_and_card_reply(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_LANG", "en")
    monkeypatch.setattr("freehand.gateway.adapters.kook.time.time", lambda: 1_900_000_000.0)
    assert KookAdapter.supports_live_turn_card is False
    assert KookAdapter.supports_edit is True

    second_step_started = threading.Event()
    allow_finish = threading.Event()

    def _final_reply(_body: dict[str, Any]) -> dict[str, Any]:
        second_step_started.set()
        allow_finish.wait(timeout=10.0)
        return {"content": "KOOK reply with **KOOK_E2E_OK**."}

    srv = FakeChat([
        {"tool_calls": [("bash", {"command": "echo KOOK_STEP_1"})]},
        {"tool_calls": [("bash", {"command": "echo KOOK_STEP_2"})]},
        _final_reply,
    ])
    httpd, _hub, store, opener, adapter, gw = _setup_hub_and_kook(tmp_path, srv, progress_interval_s=0.0)
    try:
        # 1. Unknown DM -> pairing challenge card, zero model calls.
        adapter.handle_gateway_frame(_dm_frame(1, "user-1", "hello", msg_id="m-pair"))
        dm_calls = opener.endpoint_calls("direct-message/create")
        assert len(dm_calls) == 1
        assert dm_calls[0]["body"]["chat_code"] == "code-dm-1"
        assert "Pairing code:" in dm_calls[0]["body"]["content"]
        assert len(srv.requests) == 0
        pending = store.redacted_status()["pairings"]
        assert len(pending) == 1
        code = pending[0]["code"]

        # 2. Approve pairing code -> owner DM gets THINKING reaction, editable KMarkdown progress stub,
        #    deleted stub, final rich CardMessage reply (no Stop button), and OK reaction.
        approved = store.approve_code(code)
        assert approved["platform"] == "kook" and approved["user_id"] == "user-1"

        adapter.handle_gateway_frame(_dm_frame(2, "user-1", "Run the check", msg_id="m-turn-1"))
        assert second_step_started.wait(timeout=10.0), "tool loop did not reach final step"
        wait_until(
            lambda: any(c["body"]["type"] == 9 for c in opener.endpoint_calls("direct-message/create")),
            timeout=10.0,
            what="lightweight KMarkdown progress stub created",
        )
        progress_stub = next(c for c in opener.endpoint_calls("direct-message/create") if c["body"]["type"] == 9)
        allow_finish.set()
        wait_until(
            lambda: any(
                c["body"]["type"] == 10 and "KOOK_E2E_OK" in c["body"]["content"]
                for c in opener.endpoint_calls("direct-message/create")
            ),
            timeout=15.0,
            what="final KOOK CardMessage reply",
        )
        wait_until(
            lambda: any(
                c["body"].get("msg_id") == progress_stub["msg_id"]
                for c in opener.endpoint_calls("direct-message/delete")
            ),
            timeout=10.0,
            what="progress stub deleted after final reply",
        )
        wait_until(
            lambda: any(c["body"].get("emoji") == "✅" for c in opener.endpoint_calls("direct-message/add-reaction")),
            timeout=10.0,
            what="OK reaction added",
        )
        add_emojis = [c["body"]["emoji"] for c in opener.endpoint_calls("direct-message/add-reaction")]
        del_emojis = [c["body"]["emoji"] for c in opener.endpoint_calls("direct-message/delete-reaction")]
        assert "⏳" in add_emojis and "⏳" in del_emojis and "✅" in add_emojis
        updates = opener.endpoint_calls("direct-message/update")
        assert updates and updates[0]["body"]["msg_id"] == progress_stub["msg_id"]
        final_reply_call = [
            c for c in opener.endpoint_calls("direct-message/create")
            if c["body"]["type"] == 10 and "KOOK_E2E_OK" in c["body"]["content"]
        ][-1]
        final_cards = _parse_cards(final_reply_call)
        assert final_cards and "stop_turn" not in json.dumps(final_cards)
    finally:
        allow_finish.set()
        gw.stop()
        srv.close()
        httpd.server_close()


def test_kook_e2e_group_mentions_allowlist_and_peer_bot_framing(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_LANG", "en")
    monkeypatch.setattr("freehand.gateway.adapters.kook.time.time", lambda: 1_900_000_000.0)

    seen_prompts: list[str] = []

    def _capture(body: dict[str, Any]) -> dict[str, Any]:
        for msg in body.get("messages") or []:
            if msg.get("role") == "user":
                seen_prompts.append(str(msg.get("content") or ""))
        return {"content": f"ack-{len(seen_prompts)}"}

    srv = FakeChat([_capture, _capture, _capture])
    httpd, _hub, store, opener, adapter, gw = _setup_hub_and_kook(
        tmp_path,
        srv,
        adapter_cfg={
            "allowed_mention_group_ids": ["ch-allow"],
            "peer_bot_open_ids": ["peer-bot-7"],
        },
    )
    try:
        store.allow_owner("kook", "owner-1")
        store.bind_chat("kook", "ch-allow", "canonical")

        # Non-allowlisted group non-owner @mention is dropped.
        adapter.handle_gateway_frame(
            _group_frame(1, "ch-deny", "member-2", "(met)bot-100(met) hi", msg_id="g-deny", mention_ids=["bot-100"])
        )
        # Allowlisted group non-owner WITHOUT @mention is ignored.
        adapter.handle_gateway_frame(
            _group_frame(2, "ch-allow", "member-2", "just chatting", msg_id="g-nomention", mention_ids=[])
        )
        assert len(srv.requests) == 0

        # Allowlisted group non-owner @mention routes with group-member framing.
        adapter.handle_gateway_frame(
            _group_frame(
                3,
                "ch-allow",
                "member-2",
                "(met)bot-100(met) check status",
                msg_id="g-member",
                username="Alice",
                mention_ids=["bot-100"],
            )
        )
        wait_until(lambda: len(srv.requests) == 1, timeout=10.0, what="group member mention routed")
        assert "[Group member @mention | Alice]" in seen_prompts[-1]

        # Peer-bot @mention routes with peer-bot framing.
        adapter.handle_gateway_frame(
            _group_frame(
                4,
                "ch-allow",
                "peer-bot-7",
                "(met)bot-100(met) sync checkpoint",
                msg_id="g-peer",
                username="PeerBot",
                is_bot=True,
                mention_ids=["bot-100"],
            )
        )
        wait_until(lambda: len(srv.requests) == 2, timeout=10.0, what="peer bot mention routed")
        assert "[Peer bot @mention | PeerBot]" in seen_prompts[-1]

        # Both replies were sent to channel/create (not direct-message/create).
        wait_until(
            lambda: len(opener.endpoint_calls("message/create")) >= 2,
            timeout=10.0,
            what="group replies sent to message/create",
        )
    finally:
        gw.stop()
        srv.close()
        httpd.server_close()


def test_kook_notify_owner_and_cli_wizard_secret_channel(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAY_LANG", "en")
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "home"))
    assert "kook" in KNOWN_PLATFORMS
    assert "kook" in feishu_card.CHANNEL_SECRET_FIELDS
    assert feishu_card._channel_secret_fields("kook", lang="en")[0][0] == "bot_token"

    srv = FakeChat([])
    httpd, _hub, store, opener, _adapter, gw = _setup_hub_and_kook(tmp_path, srv)
    try:
        # Bare owner ID resolves to dm:<uid> for KOOK.
        store.allow_owner("kook", "owner-42")
        assert gw.resolve_owner_dm("kook", "") == ("kook", "dm:owner-42")

        # Default notify_owner -> CardMessage (type=10).
        r_card = gw.notify_owner("Build passed", channel="kook")
        assert r_card["delivered"] is True and r_card["chat_id"] == "dm:owner-42"
        last_card = opener.endpoint_calls("direct-message/create")[-1]
        assert last_card["body"]["type"] == 10 and last_card["body"]["target_id"] == "owner-42"

        # as_text=True -> KMarkdown (type=9).
        r_txt = gw.notify_owner("Plain **status**", channel="kook", as_text=True)
        assert r_txt["delivered"] is True
        last_txt = opener.endpoint_calls("direct-message/create")[-1]
        assert last_txt["body"]["type"] == 9 and "Plain **status**" in last_txt["body"]["content"]

        # mentions=(...) -> KMarkdown with (met)<uid>(met) prefix (strips optional :Name).
        r_at = gw.notify_owner("Please review", platform="kook", chat_id="ch-99", mentions=("u-77:Alice",))
        assert r_at["delivered"] is True
        last_at = opener.endpoint_calls("message/create")[-1]
        assert last_at["body"]["type"] == 9
        assert "(met)u-77(met)" in last_at["body"]["content"]
        assert "Alice" not in last_at["body"]["content"]

        # Auto mode with mentions targets paired KOOK owner DM cleanly.
        r_auto_at = gw.notify_owner("Ping owner", mentions=("owner-42",))
        assert r_auto_at["delivered"] is True and r_auto_at["platform"] == "kook"
    finally:
        gw.stop()
        srv.close()
        httpd.server_close()

    # /secret channel kook usage hint & Secret Card 2.0 form build.
    from freehand.gateway import commands
    from freehand.gateway.types import InboundMessage

    sent_cards: list[dict[str, Any]] = []

    class _FakeMgr:
        def send_secret_card(self, **kwargs: Any) -> None:
            sent_cards.append(kwargs)

    help_reply = commands.handle_command(
        _FakeMgr(),
        InboundMessage(platform="feishu", chat_id="oc_1", sender_id="ou_1", is_dm=True, text="/secret channel"),
    )
    assert "kook" in (help_reply or "")
    commands.handle_command(
        _FakeMgr(),
        InboundMessage(platform="feishu", chat_id="oc_1", sender_id="ou_1", is_dm=True, text="/secret channel kook"),
    )
    assert sent_cards and sent_cards[-1]["kind"] == "channel" and sent_cards[-1]["target"] == "kook"
    sec_card = feishu_card.build_secret_input_card(nonce="n-kook", kind="channel", target="kook", home=tmp_path)
    assert "KOOK" in json.dumps(sec_card, ensure_ascii=False)

    # CLI: `ray gateway add-channel kook --env-ref bot_token=KOOK_BOT_TOKEN --json`.
    ch_home = tmp_path / "cli-home"
    monkeypatch.setattr(assistant_home, "_resolve_home_path", lambda: ch_home)
    monkeypatch.setattr(ChannelStore, "DEFAULT_PATH", ch_home / "channels.json", raising=False)
    rc_add = cli.main(["gateway", "add-channel", "kook", "--env-ref", "bot_token=KOOK_BOT_TOKEN", "--json"])
    assert rc_add == 0
    add_out = json.loads(capsys.readouterr().out)
    assert add_out["ok"] is True and add_out["platform"] == "kook"
    assert add_out["config"]["bot_token_env"] == "KOOK_BOT_TOKEN"

    # CLI: `ray gateway kook-init --token-stdin --owner owner-9 --client-id 12345 --no-reload --json`.
    fake_verify_opener = _RecordingKookOpener(bot_id="bot-777", username="RayCLI")
    orig_verify = kook_setup.verify_kook_token
    monkeypatch.setattr(
        kook_setup,
        "verify_kook_token",
        lambda tok, **kw: orig_verify(tok, opener=kw.pop("opener", None) or fake_verify_opener, **kw),
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KOOK_TOKEN + "\n"))
    rc_init = cli.main([
        "gateway",
        "kook-init",
        "--token-stdin",
        "--client-id",
        "12345",
        "--owner",
        "owner-9",
        "--no-reload",
        "--json",
    ])
    captured = capsys.readouterr()
    assert rc_init == 0
    init_out = json.loads(captured.out)
    assert init_out["ok"] is True and init_out["platform"] == "kook"
    assert init_out["bot_id"] == "bot-777" and init_out["owner_paired"] is True
    assert "client_id=12345" in init_out["invite_url"]
    assert FAKE_KOOK_TOKEN not in captured.out
    assert FAKE_KOOK_TOKEN not in captured.err

    # setup wizard: `run_setup_wizard("channels")` KOOK guided flow.
    wiz_home = tmp_path / "wiz-kook"
    kook_idx = list(auth_wizard._CHANNEL_TEMPLATES).index("kook") + 1
    answers = iter([str(kook_idx), "1", "54321", "owner-wiz"])
    logs: list[str] = []
    wiz_res = auth_wizard.run_setup_wizard(
        "channels",
        home_root=wiz_home,
        input_fn=lambda _p: next(answers),
        secret_fn=lambda _p: FAKE_KOOK_TOKEN,
        output_fn=logs.append,
    )
    assert wiz_res["ok"] is True
    assert wiz_res["sections"]["channels"]["platform"] == "kook"
    assert wiz_res["sections"]["channels"]["owner_paired"] is True
    assert stat.S_IMODE((wiz_home / "channels.json").stat().st_mode) == 0o600
    assert ChannelStore(wiz_home / "channels.json").is_owner("kook", "owner-wiz") is True
    assert FAKE_KOOK_TOKEN not in "\n".join(logs)
