"""Tests for per-group allowlisted non-owner human @mention support."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

from freehand.assistant import home as assistant_home
from freehand.gateway.adapters.feishu import FeishuAdapter, parse_feishu_event
from freehand.gateway.manager import FEISHU_INBOUND_TAG, GatewayManager
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import Attachment, InboundMessage
from repl_driver import wait_until


def test_channel_store_authorize_group_member_mention_allowlist_and_boundaries(tmp_path):
    store = ChannelStore(tmp_path / "channels.json")
    store.allow_owner("feishu", "ou_owner")
    store.set_adapter_config(
        "feishu",
        {
            "bot_open_id": "ou_self",
            "allowed_mention_group_ids": ["oc_allowed_1", " oc_allowed_2 "],
            "peer_bot_open_ids": ["ou_peer_bot"],
        },
    )

    # 1. Non-owner human @mention in allowlisted group -> allowed (group_member_mention).
    ok = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_allowed_1",
            sender_id="ou_member",
            sender_name="Alice",
            is_dm=False,
            text="帮我查一下今天的构建状态",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert ok.allowed is True and ok.reason == "group_member_mention"

    # 2. Non-owner human in allowlisted group WITHOUT @mention -> silently ignored.
    no_mention = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_allowed_1",
            sender_id="ou_member",
            is_dm=False,
            text="随便聊聊",
            mentioned_bot=False,
            is_bot=False,
        )
    )
    assert no_mention.allowed is False
    assert no_mention.reason == "group_non_owner_ignored"
    assert no_mention.reply_text is None

    # 3. Non-owner human @mention in NON-allowlisted group -> silently ignored.
    other_group = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_other_group",
            sender_id="ou_member",
            is_dm=False,
            text="帮我看看",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert other_group.allowed is False
    assert other_group.reason == "group_non_owner_ignored"
    assert other_group.reply_text is None

    # 4. Non-owner human DM -> still requires pairing even if chat_id collides with allowlist.
    dm = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_allowed_1",
            sender_id="ou_member",
            is_dm=True,
            text="私聊一下",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert dm.allowed is False
    assert dm.reason == "pairing_required"
    assert dm.challenge_code

    # 5. Unlisted bot @mention in allowlisted group -> still denied (cannot bypass peer_bot_open_ids).
    unlisted_bot = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_allowed_1",
            sender_id="ou_stranger_bot",
            is_dm=False,
            text="hi",
            mentioned_bot=True,
            is_bot=True,
        )
    )
    assert unlisted_bot.allowed is False
    assert unlisted_bot.reason == "group_non_owner_ignored"

    # 6. Allowlisted peer bot still authorizes via peer_bot_group_mention.
    peer_bot = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_allowed_1",
            sender_id="ou_peer_bot",
            is_dm=False,
            text="hi",
            mentioned_bot=True,
            is_bot=True,
        )
    )
    assert peer_bot.allowed is True and peer_bot.reason == "peer_bot_group_mention"

    # 7. Empty chat_id is denied fail-closed.
    empty_chat = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="  ",
            sender_id="ou_member",
            is_dm=False,
            text="hi",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert empty_chat.allowed is False and empty_chat.reason == "group_non_owner_ignored"

    # 8. Comma-separated string config format is also supported.
    store.set_adapter_config(
        "feishu",
        {"allowed_mention_group_ids": "oc_csv_1, oc_csv_2 ,"},
    )
    csv_ok = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_csv_2",
            sender_id="ou_member",
            is_dm=False,
            text="hi",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert csv_ok.allowed is True and csv_ok.reason == "group_member_mention"

    # 9. Owner in allowlisted group still authorizes as owner_group (not group_member_mention).
    owner_grp = store.authorize(
        InboundMessage(
            platform="feishu",
            chat_id="oc_csv_2",
            sender_id="ou_owner",
            is_dm=False,
            text="hi",
            mentioned_bot=True,
            is_bot=False,
        )
    )
    assert owner_grp.allowed is True and owner_grp.reason == "owner_group"

    # 10. Self IDs and blank sender_id are denied even when is_bot=False in an allowlisted group.
    store.set_adapter_config(
        "feishu",
        {
            "bot_open_id": "ou_self",
            "self_open_ids": ["ou_self_alias"],
            "allowed_mention_group_ids": ["oc_allowed_1"],
        },
    )
    for bad_sender in ("ou_self", "ou_self_alias", "  "):
        denied_self = store.authorize(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed_1",
                sender_id=bad_sender,
                is_dm=False,
                text="ping",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert denied_self.allowed is False and denied_self.reason == "group_non_owner_ignored"


class _FakeController:
    def __init__(self, session_dir):
        self.dir = session_dir
        self.busy = False
        self.sent: list[str] = []
        self.send_calls: list[tuple[str, str]] = []
        self.interrupt_calls = 0

    def send(self, text, *, images=None, mode="steer", source="", origin=None):
        self.sent.append(text)
        self.send_calls.append((text, mode))
        return "queued" if self.busy else "started"

    def interrupt(self):
        self.interrupt_calls += 1


def _make_gateway(tmp_path, *, debounce_s: float = 0.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = ChannelStore(tmp_path / "channels.json")
    store.allow_owner("feishu", "ou_owner")
    store.set_adapter_config(
        "feishu",
        {
            "bot_open_id": "ou_self",
            "allowed_mention_group_ids": ["oc_allowed"],
            "peer_bot_open_ids": ["ou_peer_bot"],
        },
    )
    sess_dir = tmp_path / "session"
    sess_dir.mkdir(exist_ok=True)
    ctrl = _FakeController(sess_dir)
    hub = SimpleNamespace(expand=lambda _ctrl, text: text)
    gw = GatewayManager(hub=hub, store=store, adapters={}, debounce_s=debounce_s)
    gw.resolve_controller = lambda msg, create=True: ctrl
    return gw, store, ctrl


def test_manager_blocks_non_owner_slash_commands_and_quiet_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path / "home"))
    quiet_calls: list[dict] = []
    monkeypatch.setattr(
        assistant_home,
        "set_quiet_mode",
        lambda **kwargs: quiet_calls.append(kwargs),
    )

    gw, _store, ctrl = _make_gateway(tmp_path, debounce_s=0.0)
    try:
        # Non-owner slash commands (/bind, /stop, /status, leading spaces) are silently ignored.
        for cmd_text in ("/bind canonical", "/stop", "  /status", "/quiet 12"):
            res = gw.handle_inbound(
                InboundMessage(
                    platform="feishu",
                    chat_id="oc_allowed",
                    sender_id="ou_member",
                    sender_name="Alice",
                    is_dm=False,
                    text=cmd_text,
                    mentioned_bot=True,
                    is_bot=False,
                )
            )
            assert res == {"status": "ignored", "reason": "non_owner_command_ignored", "async": False}
        assert ctrl.sent == []

        # Peer bot slash commands still return peer_bot_command_ignored (no regression).
        bot_cmd = gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_peer_bot",
                sender_name="PeerBot",
                is_dm=False,
                text="/stop",
                mentioned_bot=True,
                is_bot=True,
            )
        )
        assert bot_cmd == {"status": "ignored", "reason": "peer_bot_command_ignored", "async": False}

        # Non-owner human saying a quiet phrase must NOT trigger quiet mode.
        res_quiet = gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member",
                sender_name="Alice",
                is_dm=False,
                text="不要推送 quiet down",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert res_quiet["status"] in ("sent", "started", "queued", "dispatched") or len(ctrl.sent) == 1
        assert quiet_calls == []

        # Owner saying the same quiet phrase DOES trigger quiet mode.
        gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_owner",
                sender_name="Owner",
                is_dm=False,
                text="不要推送 quiet down",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert len(quiet_calls) == 1
    finally:
        gw.stop()


def test_manager_frames_group_member_identity_across_direct_and_debounce_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path / "home"))
    gw, _store, ctrl = _make_gateway(tmp_path, debounce_s=0.0)
    try:
        # Non-owner with sender_name gets [Group member @mention | Alice].
        gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member_1",
                sender_name="Alice",
                is_dm=False,
                text="帮我总结下这个 PR",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert len(ctrl.sent) == 1
        assert ctrl.sent[0] == f"{FEISHU_INBOUND_TAG}\n[Group member @mention | Alice]\n帮我总结下这个 PR"

        # Non-owner without sender_name falls back to sender_id.
        gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member_2",
                sender_name="  ",
                is_dm=False,
                text="查下报错",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert len(ctrl.sent) == 2
        assert ctrl.sent[1] == f"{FEISHU_INBOUND_TAG}\n[Group member @mention | ou_member_2]\n查下报错"

        # Owner message has NO [Group member @mention | ...] prefix.
        gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_owner",
                sender_name="Owner",
                is_dm=False,
                text="我自己问一句",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert len(ctrl.sent) == 3
        assert ctrl.sent[2] == f"{FEISHU_INBOUND_TAG}\n我自己问一句"
        assert "[Group member @mention" not in ctrl.sent[2]
    finally:
        gw.stop()

    # Verify debounce/burst coalescing path preserves the [Group member @mention | ...] annotation.
    gw_burst, _store2, ctrl_burst = _make_gateway(tmp_path / "burst", debounce_s=0.05)
    try:
        r1 = gw_burst.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member_3",
                sender_name="Bob",
                is_dm=False,
                text="第一句",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        r2 = gw_burst.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member_3",
                sender_name="Bob",
                is_dm=False,
                text="第二句",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert r1["status"] == "coalescing" and r2["status"] == "coalescing"
        wait_until(lambda: len(ctrl_burst.sent) == 1, timeout=3.0)
        assert ctrl_burst.sent[0] == f"{FEISHU_INBOUND_TAG}\n[Group member @mention | Bob]\n第一句\n第二句"
    finally:
        gw_burst.stop()


def test_feishu_adapter_sets_mentioned_bot_for_group_human_mentions():
    # 1. Webhook/event parser path (parse_feishu_event).
    event = {
        "event": {
            "sender": {
                "sender_type": "user",
                "sender_id": {"open_id": "ou_member"},
            },
            "message": {
                "message_id": "om_grp_1",
                "chat_id": "oc_allowed",
                "chat_type": "group",
                "message_type": "text",
                "create_time": str(int(time.time() * 1000)),
                "content": json.dumps({"text": "@_user_1 帮我看看日志"}),
                "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_self"}, "name": "Ray"}],
            },
        }
    }
    parsed = parse_feishu_event(event, bot_open_id="ou_self")
    assert parsed is not None
    assert parsed.is_dm is False
    assert parsed.is_bot is False
    assert parsed.mentioned_bot is True
    assert parsed.chat_id == "oc_allowed"
    assert parsed.sender_id == "ou_member"
    assert parsed.text == "帮我看看日志"

    # 2. SDK message handler path when sdk_msg.mentioned_bot=True.
    received: list[InboundMessage] = []
    adapter = FeishuAdapter({"app_id": "a", "app_secret": "s", "bot_open_id": "ou_self"})
    adapter._on_message = received.append
    sdk_msg_flag = SimpleNamespace(
        id="om_sdk_1",
        message_id="om_sdk_1",
        create_time=int(time.time() * 1000),
        chat_id="oc_allowed",
        chat_type="group",
        sender_id="ou_member",
        sender_name="Alice",
        sender_type="user",
        sender=SimpleNamespace(open_id="ou_member", display_name="Alice", sender_type="user", is_bot=False),
        mentions=[SimpleNamespace(open_id="ou_self", is_bot=True)],
        mentioned_bot=True,
        body_text="@_user_1 帮我看下进展",
        content_text="@_user_1 帮我看下进展",
        reply_to_message_id=None,
        resources=[],
        raw={},
    )
    asyncio.run(adapter._on_sdk_message(sdk_msg_flag))
    assert len(received) == 1
    assert received[0].mentioned_bot is True
    assert received[0].is_bot is False
    assert received[0].is_dm is False
    assert received[0].chat_id == "oc_allowed"
    assert received[0].sender_name == "Alice"
    assert received[0].text == "帮我看下进展"

    # 3. SDK message handler lazily syncs bot_open_id from channel even for human group mentions.
    received_lazy: list[InboundMessage] = []
    adapter_lazy = FeishuAdapter({"app_id": "a", "app_secret": "s"})
    adapter_lazy._on_message = received_lazy.append
    adapter_lazy._channel = SimpleNamespace(
        bot_identity=lambda: SimpleNamespace(open_id="ou_self_lazy"),
    )
    sdk_msg_lazy = SimpleNamespace(
        id="om_sdk_2",
        message_id="om_sdk_2",
        create_time=int(time.time() * 1000),
        chat_id="oc_allowed",
        chat_type="group",
        sender_id="ou_member",
        sender_name="Bob",
        sender_type="user",
        sender=SimpleNamespace(open_id="ou_member", display_name="Bob", sender_type="user", is_bot=False),
        mentions=[SimpleNamespace(open_id="ou_self_lazy", is_bot=True)],
        mentioned_bot=False,
        body_text="@_user_1 你好",
        content_text="@_user_1 你好",
        reply_to_message_id=None,
        resources=[],
        raw={},
    )
    asyncio.run(adapter_lazy._on_sdk_message(sdk_msg_lazy))
    assert len(received_lazy) == 1
    assert adapter_lazy.bot_open_id == "ou_self_lazy"
    assert received_lazy[0].mentioned_bot is True
    assert received_lazy[0].sender_name == "Bob"
    assert received_lazy[0].text == "你好"


def test_manager_busy_triage_preserves_group_member_prefix_and_non_feishu_framing(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path / "home"))
    gw, _store, ctrl = _make_gateway(tmp_path, debounce_s=0.0)
    try:
        # Non-Feishu platform gets [Group member @mention | ...] without FEISHU_INBOUND_TAG.
        local_msg = InboundMessage(
            platform="local",
            chat_id="grp_1",
            sender_id="u_member",
            sender_name="Charlie",
            is_dm=False,
            text="check logs",
            mentioned_bot=True,
            is_bot=False,
        )
        assert gw._frame_inbound_text(local_msg, "check logs", is_group_member=True) == (
            "[Group member @mention | Charlie]\ncheck logs"
        )
        assert gw._frame_inbound_text(local_msg, "check logs", is_group_member=False) == "check logs"

        # Busy triage path passes [Group member @mention | ...] in both triage_text and forwarded prompt.
        seen_triage_texts: list[str] = []

        def fake_triage(_controller, text, **_kwargs):
            seen_triage_texts.append(text)
            return {"route": "defer", "ack": "", "reply": ""}

        ctrl.busy = True
        gw._triage_fn = fake_triage
        gw._snapshot_busy_context = lambda *_a, **_kw: {
            "elapsed_s": 10.0,
            "tool_count": 2,
            "turn_text": "running task",
            "recent_steps": [],
            "retrying": False,
        }
        res = gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member",
                sender_name="Alice",
                is_dm=False,
                text="顺便帮我查下这个接口",
                mentioned_bot=True,
                is_bot=False,
            )
        )
        assert res["status"] == "triaging"
        wait_until(lambda: len(ctrl.sent) == 1, timeout=3.0)
        assert seen_triage_texts == ["[Group member @mention | Alice]\n顺便帮我查下这个接口"]
        assert ctrl.sent[0] == f"{FEISHU_INBOUND_TAG}\n[Group member @mention | Alice]\n顺便帮我查下这个接口"
    finally:
        gw.stop()


def test_manager_blocks_group_member_interrupt_worker_control_and_busy_steer(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path / "home"))
    gw, _store, ctrl = _make_gateway(tmp_path, debounce_s=0.0)
    worker_sent: list[tuple[str, str]] = []
    worker_spawned: list[tuple[str, dict]] = []
    gw.hub.workers = SimpleNamespace(
        list_workers=lambda **_kw: {"workers": [{"id": "w-1", "title": "Job", "status": "running"}]},
        send=lambda wid, msg: worker_sent.append((wid, msg)),
        spawn=lambda prompt, **kw: worker_spawned.append((prompt, kw)) or {"title": kw.get("title", "")},
    )
    ctrl.busy = True
    ctrl.agent = SimpleNamespace(cfg={"provider": "openai-chat", "model": "mock"})
    gw._snapshot_busy_context = lambda *_a, **_kw: {
        "elapsed_s": 10.0,
        "tool_count": 2,
        "turn_text": "owner task",
        "recent_steps": [],
        "retrying": False,
    }
    try:
        # 1. Natural interrupt phrases from non-owner group member never interrupt and always queue.
        triage_results: list[dict | Exception] = [
            {"route": "interrupt", "ack": "", "reply": ""},
            {"route": "interrupt", "ack": "", "reply": ""},
            {"route": "steer_worker", "ack": "", "reply": "", "target_worker_id": "w-1", "worker_message": "x"},
            {"route": "spawn_worker", "ack": "", "reply": "", "worker_title": "T", "worker_prompt": "P"},
            {"route": "steer", "ack": "", "reply": ""},
            RuntimeError("triage boom"),
        ]

        def fake_triage(_controller, _text, **_kwargs):
            item = triage_results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        gw._triage_fn = fake_triage
        for idx, body in enumerate(["先停一下", "stop now", "改下后台", "另开任务", "补充一下", "异常回退"]):
            res = gw.handle_inbound(
                InboundMessage(
                    platform="feishu",
                    chat_id="oc_allowed",
                    sender_id="ou_member",
                    sender_name="Alice",
                    is_dm=False,
                    text=body,
                    mentioned_bot=True,
                    is_bot=False,
                    message_id=f"om_blk_{idx}",
                )
            )
            assert res["status"] == "triaging"
        wait_until(lambda: len(ctrl.send_calls) == 6, timeout=3.0)
        assert ctrl.interrupt_calls == 0
        assert worker_sent == []
        assert worker_spawned == []
        assert [mode for _txt, mode in ctrl.send_calls] == ["queue"] * 6

        # 2. Untriaged busy path (no triage backend or with attachment) queues instead of steering.
        ctrl.agent = None
        gw._triage_fn = None
        r_plain = gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member",
                sender_name="Alice",
                is_dm=False,
                text="顺便看一眼",
                mentioned_bot=True,
                is_bot=False,
                message_id="om_blk_plain",
            )
        )
        r_att = gw.handle_inbound(
            InboundMessage(
                platform="feishu",
                chat_id="oc_allowed",
                sender_id="ou_member",
                sender_name="Alice",
                is_dm=False,
                text="看这个图",
                attachments=[Attachment(kind="image", name="a.png", mime="image/png", data=b"\x89PNG\r\n\x1a\n")],
                mentioned_bot=True,
                is_bot=False,
                message_id="om_blk_att",
            )
        )
        assert r_plain["status"] == "queued"
        assert r_att["status"] == "queued"
        assert [mode for _txt, mode in ctrl.send_calls[-2:]] == ["queue", "queue"]
    finally:
        gw.stop()


def test_feishu_mention_slash_command_blocked_and_bot_identity_variants(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path / "home"))
    event = {
        "event": {
            "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_member"}},
            "message": {
                "message_id": "om_cmd_1",
                "chat_id": "oc_allowed",
                "chat_type": "group",
                "message_type": "text",
                "create_time": str(int(time.time() * 1000)),
                "content": json.dumps({"text": "@_user_1 /model"}),
                "mentions": [{"key": "@_user_1", "id": {"open_id": "ou_self"}, "name": "Ray"}],
            },
        }
    }
    parsed = parse_feishu_event(event, bot_open_id="ou_self")
    assert parsed is not None and parsed.text == "/model"

    gw, _store, ctrl = _make_gateway(tmp_path, debounce_s=0.0)
    try:
        assert gw.handle_inbound(parsed) == {
            "status": "ignored",
            "reason": "non_owner_command_ignored",
            "async": False,
        }
        assert ctrl.sent == []
    finally:
        gw.stop()

    # Non-callable bot_identity syncs cleanly.
    got_obj: list[InboundMessage] = []
    ad_obj = FeishuAdapter({"app_id": "a", "app_secret": "s"})
    ad_obj._on_message = got_obj.append
    ad_obj._channel = SimpleNamespace(bot_identity=SimpleNamespace(open_id="ou_self_obj"))
    sdk_msg = SimpleNamespace(
        id="om_obj_1",
        message_id="om_obj_1",
        create_time=int(time.time() * 1000),
        chat_id="oc_allowed",
        chat_type="group",
        sender_id="ou_member",
        sender_name="Alice",
        sender_type="user",
        sender=SimpleNamespace(open_id="ou_member", display_name="Alice", sender_type="user", is_bot=False),
        mentions=[SimpleNamespace(open_id="ou_self_obj", is_bot=True)],
        mentioned_bot=False,
        body_text="@_user_1 /model",
        content_text="@_user_1 /model",
        reply_to_message_id=None,
        resources=[],
        raw={},
    )
    asyncio.run(ad_obj._on_sdk_message(sdk_msg))
    assert ad_obj.bot_open_id == "ou_self_obj"
    assert len(got_obj) == 1 and got_obj[0].text == "/model"

    # Missing bot_identity does not raise.
    got_missing: list[InboundMessage] = []
    ad_missing = FeishuAdapter({"app_id": "a", "app_secret": "s"})
    ad_missing._on_message = got_missing.append
    ad_missing._channel = SimpleNamespace()
    sdk_msg_missing = SimpleNamespace(**{**sdk_msg.__dict__, "mentioned_bot": True, "body_text": "@_user_1 hi"})
    asyncio.run(ad_missing._on_sdk_message(sdk_msg_missing))
    assert ad_missing.bot_open_id == ""
    assert len(got_missing) == 1 and got_missing[0].text == "hi"
