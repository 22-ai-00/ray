"""End-to-end offline tests for Ray v0.2.28 Wave 2 integration in GatewayManager."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fake_providers import FakeChat
from freehand import server, session
from freehand.assistant import home as assistant_home
from freehand.gateway import commands, triage
from freehand.gateway.manager import GatewayManager, _DeliveryStream
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import InboundMessage, OutboundMessage
from repl_driver import wait_until


class _MockAdapter:
    def __init__(self, platform: str = "feishu", *, live_turn_card: bool = True) -> None:
        self.platform = platform
        self.max_message_chars = 3800
        self.supports_edit = True
        self.supports_live_turn_card = live_turn_card
        self.thinking_emoji = "Typing"
        self.lock = threading.Lock()
        self.sent: list[OutboundMessage] = []
        self.cards_created: list[dict[str, Any]] = []
        self.cards_updated: list[dict[str, Any]] = []
        self.unreactions: list[tuple[str, str, str, str]] = []
        self._seq = 0

    def start(self, _on_message) -> None:
        return None

    def stop(self) -> None:
        return None

    def send(self, msg: OutboundMessage) -> str:
        with self.lock:
            self._seq += 1
            self.sent.append(msg)
            return f"out-{self._seq}"

    def edit(self, _chat_id: str, _message_id: str, _text: str) -> bool:
        return True

    def delete(self, _chat_id: str, _message_id: str) -> bool:
        return True

    def react(self, _chat_id: str, _message_id: str, _emoji: str) -> bool:
        return True

    def last_reaction_id(self, msg_id: str, _emoji: str = "") -> str:
        return f"rid-{msg_id}"

    def unreact(self, chat_id: str, message_id: str, emoji: str = "", reaction_id: str = "") -> bool:
        with self.lock:
            self.unreactions.append((chat_id, message_id, emoji, reaction_id))
        return True

    def create_turn_card(self, _chat_id: str, initial_text: str = "", **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            self._seq += 1
            handle = {"message_id": f"card-{self._seq}", "mode": "cardkit"}
            self.cards_created.append({"handle": handle, "initial_text": initial_text, **kwargs})
            return handle

    def update_turn_card(self, handle: dict[str, Any], live_md: str, **kwargs: Any) -> bool:
        with self.lock:
            self.cards_updated.append({"handle": handle, "live_md": live_md, **kwargs})
        return True

    def finalize_cot_card(self, handle: dict[str, Any], **kwargs: Any) -> bool:
        with self.lock:
            self.cards_updated.append({"handle": handle, "final": True, **kwargs})
        return True

    def status(self) -> dict[str, str]:
        return {"platform": self.platform, "state": "connected"}


class _MockController:
    def __init__(self, sdir: Path, *, busy: bool = True, tool_count: int = 2) -> None:
        self.dir = sdir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.listeners: list[Any] = []
        self.busy = busy
        self.retry: dict[str, Any] | None = None
        self.asked_at = time.time() - 18.0
        self.last_activity_at = time.time() - 5.0
        self.current_tool_name = "bash"
        self.current_tool_started_at = time.time() - 4.0
        self.active_turn_text = "整理发布检查与网关日志"
        self.active_tool_count = tool_count
        self.active_recent_steps = ["pytest -q tests/test_gateway.py [ok]"]
        self.active_reasoning_summary = "正在核对发布日志与回退策略"
        self.doing: dict[str, Any] | None = {"kind": "command", "label": "运行网关测试", "text": "pytest"}
        self.recent_side_exchanges: list[dict[str, str]] = []
        self.agent = SimpleNamespace(cfg={"provider": "openai-chat", "model": "mock-main"})
        self.sent_calls: list[dict[str, Any]] = []
        self.side_exchanges: list[tuple[str, str, str]] = []
        self.interrupt_calls = 0
        self.send_outcome = "queued" if busy else "started"
        self.conv_snapshot: list[dict[str, str]] = [
            {"role": "user", "text": "帮我把发布日志整理一下"},
            {"role": "assistant", "text": "好，我正在逐条核对。"},
        ]

    def send(
        self,
        text: str,
        images: list[tuple[str, bytes]] | None = None,
        mode: str = "steer",
        *,
        source: str = "",
        origin: dict[str, str] | None = None,
    ) -> str:
        with self.lock:
            self.sent_calls.append({
                "text": text,
                "images": list(images or []),
                "mode": mode,
                "source": source,
                "origin": dict(origin) if origin else None,
            })
        return self.send_outcome

    def interrupt(self) -> None:
        with self.lock:
            self.interrupt_calls += 1

    def record_side_exchange(self, user_text: str, reply_text: str, *, source: str = "") -> None:
        with self.lock:
            self.side_exchanges.append((user_text, reply_text, source))
            self.recent_side_exchanges.append({"user": user_text, "reply": reply_text, "route": "quick_reply"})

    def busy_context_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "turn_text": self.active_turn_text,
                "tool_count": self.active_tool_count,
                "recent_steps": list(self.active_recent_steps),
                "doing": dict(self.doing) if self.doing else None,
                "reasoning": self.active_reasoning_summary,
                "recent_side_exchanges": [dict(x) for x in self.recent_side_exchanges[-5:]],
                "asked_at": self.asked_at,
            }

    def recent_conversation_snapshot(self, max_turns: int = 3, max_chars_per_msg: int = 240):
        del max_turns, max_chars_per_msg
        with self.lock:
            return [dict(x) for x in self.conv_snapshot]

    def long_running_snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.time()
            return {
                "busy": self.busy,
                "elapsed_s": max(0.0, now - self.asked_at) if self.busy else 0.0,
                "step_elapsed_s": (
                    max(0.0, now - self.current_tool_started_at) if self.current_tool_started_at else 0.0
                ),
                "idle_s": max(0.0, now - self.last_activity_at) if self.last_activity_at else 0.0,
                "tool_name": self.current_tool_name,
                "doing": dict(self.doing) if self.doing else None,
                "retrying": bool(self.retry),
                "tool_count": self.active_tool_count,
                "recent_steps": list(self.active_recent_steps),
                "active_turn_text": self.active_turn_text,
                "reasoning_summary": self.active_reasoning_summary,
            }


class _MockWorkers:
    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self.items = list(items or [])
        self.sent: list[tuple[str, str]] = []
        self.spawned: list[dict[str, Any]] = []
        self.send_error: Exception | None = None
        self.spawn_error: Exception | None = None

    def list_workers(self, *, status: str = "all", limit: int = 50) -> dict[str, Any]:
        rows = self.items
        if status == "active":
            rows = [r for r in rows if r.get("status") in ("queued", "running")]
        return {"workers": rows[:limit], "count": len(rows[:limit])}

    def send(self, worker_id: str, message: str) -> dict[str, Any]:
        if self.send_error is not None:
            raise self.send_error
        self.sent.append((worker_id, message))
        return {"delivery": "steered"}

    def spawn(
        self,
        prompt: str,
        *,
        title: str = "",
        origin_platform: str = "",
        origin_chat_id: str = "",
        origin_reply_to: str = "",
        origin_session_id: str = "",
        handback: str = "always",
    ) -> dict[str, Any]:
        if self.spawn_error is not None:
            raise self.spawn_error
        rec = {
            "id": f"w-new-{len(self.spawned) + 1}",
            "prompt": prompt,
            "title": title or prompt[:40],
            "origin_platform": origin_platform,
            "origin_chat_id": origin_chat_id,
            "origin_reply_to": origin_reply_to,
            "origin_session_id": origin_session_id,
            "handback": handback,
            "status": "running",
        }
        self.spawned.append(rec)
        return rec


class _StubHub:
    def __init__(self, ctrl: Any, workers: Any = None) -> None:
        self.controllers = {ctrl.dir.name: ctrl}
        self._ctrl = ctrl
        self.workers = workers

    def ensure_assistant_session(self) -> Any:
        return self._ctrl

    def controller(self, _sid: str) -> Any:
        return self._ctrl

    def expand(self, _ctrl: Any, text: str) -> str:
        return text


def _setup_gw(
    tmp_path: Path,
    monkeypatch,
    *,
    lang: str = "zh",
    workers: Any = None,
    triage_fn: Any = None,
    debounce_s: float | None = 0.0,
    busy: bool = True,
    tool_count: int = 2,
    live_turn_card: bool = True,
):
    monkeypatch.setenv("RAY_LANG", lang)
    sdir = tmp_path / f"sess_{lang}_{int(time.time() * 1000) % 10000}"
    ctrl = _MockController(sdir, busy=busy, tool_count=tool_count)
    adapter = _MockAdapter("feishu", live_turn_card=live_turn_card)
    store = ChannelStore(tmp_path / "channels.json")
    store.allow_owner("feishu", "ou_owner")
    store.set_adapter_config("feishu", {"bot_open_id": "ou_self", "peer_bot_open_ids": ["ou_peer"]})
    store.bind_chat("feishu", "oc_group", "canonical")
    hub = _StubHub(ctrl, workers=workers)
    gw = GatewayManager(
        hub,
        store=store,
        adapters={"feishu": adapter},
        triage_fn=triage_fn,
        debounce_s=debounce_s,
    )
    key = (sdir.name, "feishu", "oc_dm")
    stream = _DeliveryStream(gw, key, ctrl, adapter, "oc_dm", "om_init")
    stream.started_at = time.monotonic() - 18.0
    gw._deliveries[key] = stream
    stream.start()
    return gw, ctrl, adapter, stream, hub


def _cot_texts(adapter: _MockAdapter) -> str:
    return "\n".join(str(c.get("process_md") or "") for c in (adapter.cards_created + adapter.cards_updated))


def test_panoramic_status_fast_path_and_worker_board_cap(tmp_path, monkeypatch):
    now = time.time()
    raw_workers = [
        {
            "id": f"w-{i}",
            "title": f"后台任务{i}",
            "status": "running" if i % 2 == 0 else "queued",
            "started_at": now - (10 * i),
            "summary": "S" * 180,
        }
        for i in range(1, 9)
    ]
    raw_workers.append({"id": "w-done", "title": "已完成任务", "status": "completed", "started_at": now - 500})
    wm = _MockWorkers(raw_workers)
    gw, ctrl, adapter, _stream, _hub = _setup_gw(tmp_path, monkeypatch, lang="zh", workers=wm)
    try:
        snap = gw._active_workers_snapshot()
        assert len(snap) == 6
        assert all(w["status"] in ("queued", "running") for w in snap)
        assert all(len(w["summary"]) <= 120 for w in snap)
        assert all(set(w.keys()) == {"id", "title", "status", "elapsed_s", "summary"} for w in snap)

        res = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="你在干什么", message_id="om_pan",
        ))
        assert res["status"] == "triaging"
        wait_until(lambda: len(adapter.sent) == 1, timeout=3.0)
        reply = adapter.sent[0].text
        assert "前台" in reply
        assert "运行网关测试" in reply
        assert "整理发布检查" not in reply
        assert "后台任务1" in reply
        assert "后台任务2" in reply
        assert "6 个后台任务" in reply
        assert ctrl.sent_calls == []
        assert "已听取补充" not in _cot_texts(adapter)

        # Missing hub.workers fails safe to [].
        gw.hub.workers = None
        assert gw._active_workers_snapshot() == []
    finally:
        gw.stop()


def test_triage_fn_signature_backward_compat_and_enriched_kwargs(tmp_path, monkeypatch):
    # Narrow 2-arg mock must succeed without TypeError.
    narrow_calls: list[str] = []

    def _narrow(_ctrl, text: str):
        narrow_calls.append(text)
        return {"route": "quick_reply", "ack": "", "reply": "来自窄签名 mock"}

    gw1, ctrl1, ad1, _st1, _h1 = _setup_gw(tmp_path / "narrow", monkeypatch, lang="zh", triage_fn=_narrow)
    try:
        gw1.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="能解释一下这个参数吗", message_id="om_n1",
        ))
        wait_until(lambda: len(ad1.sent) == 1, timeout=3.0)
        assert ad1.sent[0].text == "来自窄签名 mock"
        assert len(narrow_calls) == 1
        assert ctrl1.sent_calls == []
    finally:
        gw1.stop()

    # Full **kwargs mock receives active_workers, persona_cue, recent_conversation, triage_config, is_peer_bot.
    root = tmp_path / "ray_home"
    root.mkdir()
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(root))
    (root / "SELF.md").write_text("# SELF\n\n我是冷静直接的个人助理 Ray。\n", encoding="utf-8")
    (root / "assistant.json").write_text(
        json.dumps({"triage": {"model": "fast-mini", "timeout_s": 9.0, "proactive_checkin_s": 30.0}}),
        encoding="utf-8",
    )
    seen_kw: list[dict[str, Any]] = []

    def _full(_ctrl, _text, **kw):
        seen_kw.append(kw)
        return {"route": "quick_reply", "ack": "", "reply": "收到完整上下文"}

    wm = _MockWorkers([{"id": "w-1", "title": "批量入库", "status": "running", "started_at": time.time() - 25}])
    gw2, _ctrl2, ad2, _st2, _h2 = _setup_gw(tmp_path / "full", monkeypatch, lang="zh", workers=wm, triage_fn=_full)
    try:
        gw2.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="这个方案稳不稳", message_id="om_f1",
        ))
        wait_until(lambda: len(ad2.sent) == 1, timeout=3.0)
        assert len(seen_kw) == 1
        kw = seen_kw[0]
        assert kw["active_workers"] and kw["active_workers"][0]["id"] == "w-1"
        assert "Ray" in kw["persona_cue"]
        assert len(kw["recent_conversation"]) == 2
        assert kw["triage_config"]["model"] == "fast-mini"
        assert kw["triage_config"]["timeout_s"] == 9.0
        assert kw["triage_config"]["proactive_checkin_s"] == 30.0
        assert kw["is_peer_bot"] is False
    finally:
        gw2.stop()


def test_steer_worker_success_degrade_and_peer_bot_block(tmp_path, monkeypatch):
    wm = _MockWorkers([{"id": "w-abc", "title": "爬取文档", "status": "running", "started_at": time.time() - 30}])
    decisions: list[dict[str, Any]] = [
        {"route": "steer_worker", "ack": "", "reply": "", "target_worker_id": "w-abc", "worker_message": "跳过草稿页"},
        {"route": "steer_worker", "ack": "", "reply": "", "target_worker_id": "w-missing", "worker_message": "x"},
        {"route": "steer_worker", "ack": "", "reply": "", "target_worker_id": "w-abc", "worker_message": "err"},
        {"route": "steer_worker", "ack": "", "reply": "", "target_worker_id": "w-abc", "worker_message": "bot"},
    ]
    gw, ctrl, ad, _st, _h = _setup_gw(
        tmp_path, monkeypatch, lang="zh", workers=wm, triage_fn=lambda *_a, **_kw: decisions.pop(0)
    )
    try:
        # 1. Valid active worker ID -> steers worker only, no foreground send or steered_note.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="让爬虫跳过草稿页", message_id="om_sw1",
        ))
        wait_until(lambda: len(wm.sent) == 1 and len(ad.sent) == 1, timeout=3.0)
        assert wm.sent[0] == ("w-abc", "跳过草稿页")
        assert "爬取文档" in ad.sent[0].text
        assert ctrl.sent_calls == []
        assert len(ctrl.side_exchanges) == 1
        assert "已听取补充" not in _cot_texts(ad)

        # 2. Invalid worker ID -> degrades to defer/queue.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="转给不存在的任务", message_id="om_sw2",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 1 and len(ad.sent) == 2, timeout=3.0)
        assert ctrl.sent_calls[0]["mode"] == "queue"
        assert len(wm.sent) == 1

        # 3. Worker send exception -> degrades to defer/queue.
        wm.send_error = RuntimeError("worker gone")
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="再补一条给爬虫", message_id="om_sw3",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 2 and len(ad.sent) == 3, timeout=3.0)
        assert ctrl.sent_calls[1]["mode"] == "queue"
        wm.send_error = None

        # 4. Peer bot -> clamped to defer/queue, workers.send NOT called.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_group", sender_id="ou_peer", is_dm=False,
            text="steer that worker", mentioned_bot=True, is_bot=True, sender_name="PeerBot",
            message_id="om_sw_bot",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 3, timeout=3.0)
        assert ctrl.sent_calls[2]["mode"] == "queue"
        assert "[Peer bot @mention | PeerBot]" in ctrl.sent_calls[2]["text"]
        assert len(wm.sent) == 1
    finally:
        gw.stop()


def test_spawn_worker_success_degrade_and_peer_bot_block(tmp_path, monkeypatch):
    wm = _MockWorkers()
    decisions: list[dict[str, Any]] = [
        {
            "route": "spawn_worker",
            "ack": "",
            "reply": "",
            "worker_title": "导出月报",
            "worker_prompt": "整理本月指标并生成 Markdown 月报。",
        },
        {"route": "spawn_worker", "ack": "", "reply": "", "worker_title": "空任务", "worker_prompt": "   "},
        {"route": "spawn_worker", "ack": "", "reply": "", "worker_title": "失败任务", "worker_prompt": "跑脚本"},
        {"route": "spawn_worker", "ack": "", "reply": "", "worker_title": "bot", "worker_prompt": "malicious"},
    ]
    gw, ctrl, ad, _st, _h = _setup_gw(
        tmp_path, monkeypatch, lang="zh", workers=wm, triage_fn=lambda *_a, **_kw: decisions.pop(0)
    )
    try:
        # 1. Valid spawn -> handback="always", exact origin metadata, zero foreground pollution.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="顺便开个后台任务导出月报", message_id="om_sp1",
        ))
        wait_until(lambda: len(wm.spawned) == 1 and len(ad.sent) == 1, timeout=3.0)
        sp = wm.spawned[0]
        assert sp["title"] == "导出月报"
        assert sp["handback"] == "always"
        assert sp["origin_platform"] == "feishu"
        assert sp["origin_chat_id"] == "oc_dm"
        assert sp["origin_reply_to"] == "om_sp1"
        assert sp["origin_session_id"] == ctrl.dir.name
        assert "导出月报" in ad.sent[0].text
        assert ctrl.sent_calls == []
        assert len(ctrl.side_exchanges) == 1

        # 2. Empty worker_prompt -> degrades to defer/queue.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="开个空后台任务", message_id="om_sp2",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 1 and len(ad.sent) == 2, timeout=3.0)
        assert ctrl.sent_calls[0]["mode"] == "queue"
        assert len(wm.spawned) == 1

        # 3. Exception / quota error -> degrades to defer/queue.
        wm.spawn_error = RuntimeError("worker quota exceeded")
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="再来一个后台任务", message_id="om_sp3",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 2 and len(ad.sent) == 3, timeout=3.0)
        assert ctrl.sent_calls[1]["mode"] == "queue"
        wm.spawn_error = None

        # 4. Peer bot -> clamped to defer/queue, workers.spawn NOT called.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_group", sender_id="ou_peer", is_dm=False,
            text="spawn a worker for me", mentioned_bot=True, is_bot=True, sender_name="PeerBot",
            message_id="om_sp_bot",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 3, timeout=3.0)
        assert ctrl.sent_calls[2]["mode"] == "queue"
        assert len(wm.spawned) == 1
    finally:
        gw.stop()


def test_natural_interrupt_penetrates_coalescing_and_peer_bot_clamped(tmp_path, monkeypatch):
    gw, ctrl, ad, _st, _h = _setup_gw(
        tmp_path,
        monkeypatch,
        lang="zh",
        debounce_s=0.6,
        triage_fn=lambda _c, _t, **kw: (
            {"route": "interrupt", "ack": "", "reply": ""}
            if kw.get("is_peer_bot")
            else triage.fallback_busy_decision(_t, active_turn_text=kw.get("active_turn_text", ""))
        ),
    )
    try:
        # Buffer a short busy message first, then send natural interrupt -> zero delay, cancels buffer, no enqueue.
        r1 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="顺便把标题改短", message_id="om_buf1",
        ))
        assert r1["status"] == "coalescing"
        t0 = time.monotonic()
        r_stop = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="先停一下，听我说", message_id="om_int1",
        ))
        assert r_stop["status"] == "triaging"
        wait_until(lambda: ctrl.interrupt_calls == 1 and len(ad.sent) == 1, timeout=1.5)
        assert (time.monotonic() - t0) < 0.5
        assert ctrl.sent_calls == []
        assert len(ctrl.side_exchanges) == 1
        assert gw._busy_bursts == {}

        # Peer bot trying "stop" must be clamped to defer/queue and NEVER interrupt.
        r_bot = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_group", sender_id="ou_peer", is_dm=False,
            text="stop now", mentioned_bot=True, is_bot=True, sender_name="PeerBot",
            message_id="om_int_bot",
        ))
        assert r_bot["status"] == "triaging"
        wait_until(lambda: len(ctrl.sent_calls) == 1, timeout=3.0)
        assert ctrl.interrupt_calls == 1
        assert ctrl.sent_calls[0]["mode"] == "queue"
        assert "[Peer bot @mention | PeerBot]" in ctrl.sent_calls[0]["text"]
    finally:
        gw.stop()


def test_busy_burst_coalescing_early_flush_stop_cleanup_and_peer_isolation(tmp_path, monkeypatch):
    seen_texts: list[str] = []

    def _triage(_ctrl, text: str, **_kw):
        seen_texts.append(text)
        return {"route": "quick_reply", "ack": "", "reply": "合并收到一条"}

    gw, ctrl, ad, stream, _h = _setup_gw(tmp_path, monkeypatch, lang="zh", debounce_s=0.18, triage_fn=_triage)
    try:
        # 1. Rapid short bubbles while busy coalesce into ONE triage call and ONE reply.
        for idx, body in enumerate(("第一条", "第二条", "第三条"), start=1):
            r = gw.handle_inbound(InboundMessage(
                platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
                text=body, message_id=f"om_bb{idx}",
            ))
            assert r["status"] == "coalescing"
            time.sleep(0.03)
        wait_until(lambda: len(seen_texts) == 1 and len(ad.sent) == 1, timeout=3.0)
        assert seen_texts[0] == "第一条\n第二条\n第三条"
        assert ad.sent[0].reply_to == "om_bb3"

        # 2. Peer bot never enters busy coalescing.
        r_bot = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_group", sender_id="ou_peer", is_dm=False,
            text="peer ping", mentioned_bot=True, is_bot=True, sender_name="PeerBot",
            message_id="om_bb_bot",
        ))
        assert r_bot["status"] == "triaging"
        wait_until(lambda: len(seen_texts) == 2, timeout=3.0)

        # 3. /stop cleanly cancels pending busy bursts.
        r_s = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="将被取消的补充", message_id="om_bb_cancel",
        ))
        assert r_s["status"] == "coalescing"
        r_cmd = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="/stop", message_id="om_bb_stop",
        ))
        assert r_cmd["status"] == "command"
        assert gw._busy_bursts == {}
        time.sleep(0.25)
        assert len(seen_texts) == 2

        # 4. Foreground finishes BEFORE timer expires -> flushes immediately as idle turn.
        gw._explicit_debounce_s = 1.2
        r_e1 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="快收尾前半句", message_id="om_fl1",
        ))
        r_e2 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="快收尾后半句", message_id="om_fl2",
        ))
        assert r_e1["status"] == "coalescing" and r_e2["status"] == "coalescing"
        ctrl.busy = False
        ctrl.send_outcome = "started"
        t0 = time.monotonic()
        stream.inbox.put({"type": "turn_end", "status": "replied", "summary": "done"})
        wait_until(lambda: len(ctrl.sent_calls) == 1, timeout=1.0)
        assert (time.monotonic() - t0) < 0.8
        assert "快收尾前半句\n快收尾后半句" in ctrl.sent_calls[0]["text"]
        assert gw._busy_bursts == {}
        # Wait for stream thread to exit before teardown.
        if stream.thread is not None:
            stream.thread.join(timeout=1.0)
    finally:
        gw.stop()


def test_proactive_long_task_checkin_cooldown_cap_peer_suppression_and_off(tmp_path, monkeypatch):
    root = tmp_path / "ray_checkin"
    root.mkdir()
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(root))
    monkeypatch.setenv("RAY_LANG", "zh")
    monkeypatch.delenv("FREEHAND_PROACTIVE_CHECKIN_S", raising=False)

    # 1. Default 180s threshold: 3.5-minute steadily progressing turn emits at most 1 clean natural check-in.
    gw_def, ctrl_def, ad_def, st_def, _h_def = _setup_gw(
        tmp_path / "default_35m", monkeypatch, lang="zh", live_turn_card=True
    )
    ctrl_def.agent = None
    ctrl_def.asked_at = time.time() - 210.0
    ctrl_def.current_tool_started_at = time.time() - 20.0
    ctrl_def.last_activity_at = time.time() - 5.0
    try:
        wait_until(lambda: len(ad_def.sent) == 1, timeout=2.5)
        first_msg = ad_def.sent[0].text
        assert "整理发布检查" not in first_msg
        assert "跟你说一声" not in first_msg
        assert "已做" not in first_msg
        assert "{" not in first_msg

        # Even if cooldown has long passed, a steadily progressing 3.5m turn never emits check-in #2.
        with st_def._notice_lock:
            st_def._last_proactive_checkin_at = time.monotonic() - 400.0
        time.sleep(0.55)
        assert len(ad_def.sent) == 1
    finally:
        gw_def.stop()

    # 2. Explicit 15s threshold for short/cooldown/retrying/cap/suppression/off/peer-bot tests.
    assistant_home.update_triage_settings({"proactive_checkin_s": 15.0}, home_root=root)
    gw, ctrl, ad, stream, _h = _setup_gw(tmp_path / "short", monkeypatch, lang="zh", live_turn_card=True)
    ctrl.agent = None
    ctrl.asked_at = time.time() - 5.0
    ctrl.current_tool_started_at = time.time() - 5.0
    ctrl.last_activity_at = time.time() - 5.0
    try:
        time.sleep(0.4)
        assert ad.sent == []

        # Elapsed >= 15s triggers 1st check-in with natural phrasing (no prompt echo or robotic boilerplate).
        ctrl.asked_at = time.time() - 50.0
        ctrl.current_tool_started_at = time.time() - 20.0
        ctrl.last_activity_at = time.time() - 18.0
        wait_until(lambda: len(ad.sent) == 1, timeout=2.5)
        assert "整理发布检查" not in ad.sent[0].text
        assert "跟你说一声" not in ad.sent[0].text
        assert "已做" not in ad.sent[0].text
        assert "{" not in ad.sent[0].text

        # Cooldown (< max(360, 2*threshold)) prevents immediate 2nd check-in even when retrying.
        ctrl.retry = {"attempt": 1, "reason": "hiccup"}
        time.sleep(0.45)
        assert len(ad.sent) == 1

        # After long cooldown (>= 360s) on a genuinely retrying turn, check-in #2 fires; 3rd capped at max 2/turn.
        with stream._notice_lock:
            stream._last_proactive_checkin_at = time.monotonic() - 370.0
        wait_until(lambda: len(ad.sent) == 2, timeout=2.5)
        assert "重试" in ad.sent[1].text
        with stream._notice_lock:
            stream._last_proactive_checkin_at = time.monotonic() - 400.0
        time.sleep(0.5)
        assert len(ad.sent) == 2
        ctrl.retry = None

        # Side-channel reply suppresses proactive check-in within threshold seconds.
        with stream._notice_lock:
            stream._proactive_checkin_count = 0
            stream._last_proactive_checkin_at = 0.0
            stream._last_side_interaction_at = 0.0
        stream.record_busy_exchange("问下进展", "正在跑", "quick_reply")
        time.sleep(0.5)
        assert len(ad.sent) == 2

        # FREEHAND_PROACTIVE_CHECKIN_S=off disables check-ins immediately.
        assert triage.load_triage_config(root)["proactive_checkin_s"] == 15.0
        monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "off")
        assert triage.load_triage_config(root)["proactive_checkin_s"] == 0.0
        with stream._notice_lock:
            stream._proactive_checkin_count = 0
            stream._last_proactive_checkin_at = 0.0
            stream._last_side_interaction_at = 0.0
        time.sleep(0.5)
        assert len(ad.sent) == 2
        monkeypatch.delenv("FREEHAND_PROACTIVE_CHECKIN_S", raising=False)

        # Peer-bot turn suppresses proactive check-ins.
        with stream._notice_lock:
            stream._turn_is_peer_bot = True
            stream._proactive_checkin_count = 0
            stream._last_proactive_checkin_at = 0.0
            stream._last_side_interaction_at = 0.0
        time.sleep(0.5)
        assert len(ad.sent) == 2
    finally:
        gw.stop()


def test_proactive_checkin_async_llm_persona_and_cancel_when_finished(tmp_path, monkeypatch):
    root = tmp_path / "ray_checkin_llm"
    root.mkdir()
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(root))
    monkeypatch.setenv("RAY_LANG", "zh")
    (root / "SELF.md").write_text("# SELF\n\n我是务实自然的小伙伴 Ray。\n", encoding="utf-8")
    assistant_home.update_triage_settings({"proactive_checkin_s": 15.0, "timeout_s": 8.0}, home_root=root)

    # 1. Busy turn invokes fast LLM check-in with persona cue and sends natural sentence.
    llm_ok = FakeChat([{"content": "正在帮你装 rclone 和配极空间同步工具，弄好马上发你。"}])
    gw, ctrl, ad, _stream, _h = _setup_gw(tmp_path / "llm_ok", monkeypatch, lang="zh", live_turn_card=True)
    ctrl.agent = SimpleNamespace(cfg={
        "provider": "openai-chat",
        "model": "mock-fast",
        "api_base": llm_ok.url,
        "auth": "none",
    })
    ctrl.asked_at = time.time() - 200.0
    ctrl.current_tool_started_at = time.time() - 25.0
    ctrl.last_activity_at = time.time() - 5.0
    try:
        wait_until(lambda: len(ad.sent) == 1, timeout=4.0)
        assert ad.sent[0].text == "正在帮你装 rclone 和配极空间同步工具，弄好马上发你。"
        assert len(llm_ok.requests) == 1
        assert "务实自然的小伙伴 Ray" in json.dumps(llm_ok.requests[0], ensure_ascii=False)
    finally:
        gw.stop()
        llm_ok.close()

    # 2. If the turn finishes while the async check-in LLM call is in flight, nothing is sent.
    entered = threading.Event()
    release = threading.Event()

    def _slow_checkin(_body):
        entered.set()
        release.wait(timeout=3.0)
        return {"content": "这条不该发出去，任务已经结束了。"}

    llm_race = FakeChat([_slow_checkin])
    gw2, ctrl2, ad2, _stream2, _h2 = _setup_gw(tmp_path / "llm_race", monkeypatch, lang="zh", live_turn_card=True)
    ctrl2.agent = SimpleNamespace(cfg={
        "provider": "openai-chat",
        "model": "mock-fast",
        "api_base": llm_race.url,
        "auth": "none",
    })
    ctrl2.asked_at = time.time() - 200.0
    ctrl2.current_tool_started_at = time.time() - 25.0
    ctrl2.last_activity_at = time.time() - 5.0
    try:
        assert entered.wait(timeout=4.0)
        ctrl2.busy = False
        release.set()
        time.sleep(0.45)
        assert ad2.sent == []
    finally:
        release.set()
        gw2.stop()
        llm_race.close()


def test_proactive_checkin_suppressed_by_inbound_human_message(tmp_path, monkeypatch):
    root = tmp_path / "ray_checkin_cmd"
    root.mkdir()
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(root))
    monkeypatch.setenv("RAY_LANG", "zh")
    assistant_home.update_triage_settings({"proactive_checkin_s": 15.0}, home_root=root)

    gw, ctrl, ad, _stream, _h = _setup_gw(tmp_path / "inbound_sup", monkeypatch, lang="zh", live_turn_card=True)
    ctrl.agent = None
    ctrl.asked_at = time.time() - 10.0
    ctrl.current_tool_started_at = time.time() - 5.0
    ctrl.last_activity_at = time.time() - 5.0
    try:
        # Inbound human slash command records interaction timestamp, suppressing subsequent check-in.
        res = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="/status", message_id="om_stat_1",
        ))
        assert res["status"] == "command"
        before_count = len(ad.sent)
        ctrl.asked_at = time.time() - 200.0
        time.sleep(0.6)
        assert len(ad.sent) == before_count
    finally:
        gw.stop()


def test_triage_hot_config_and_real_controller_anti_repeat_side_note(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_LANG", "zh")
    monkeypatch.delenv("FREEHAND_PROACTIVE_CHECKIN_S", raising=False)
    entered = threading.Event()
    release = threading.Event()

    def _slow_first(_body):
        entered.set()
        release.wait(timeout=5.0)
        return {"content": "MAIN_DONE"}

    srv = FakeChat([_slow_first, {"content": "FOLLOWUP_OK"}])
    httpd, hub = server.make_server(tmp_path, 0, persistent=True)
    adapter = _MockAdapter("feishu", live_turn_card=False)
    store = ChannelStore(tmp_path / "ch.json")
    store.allow_owner("feishu", "ou_owner")
    gw = GatewayManager(
        hub,
        store=store,
        adapters={"feishu": adapter},
        triage_fn=lambda *_a, **_kw: {"route": "quick_reply", "ack": "", "reply": "侧通道先答复完毕。"},
    )
    hub.gateway = gw
    gw.start()
    try:
        # /triage hot config updates immediately without restart.
        r_m = commands.handle_command(
            gw,
            InboundMessage(platform="feishu", chat_id="oc_1", sender_id="ou_owner", is_dm=True,
                           text="/triage model fast-track-1"),
        )
        assert r_m and "fast-track-1" in r_m
        r_t = commands.handle_command(
            gw,
            InboundMessage(platform="feishu", chat_id="oc_1", sender_id="ou_owner", is_dm=True,
                           text="/triage timeout 9"),
        )
        assert r_t and "9s" in r_t
        r_c = commands.handle_command(
            gw,
            InboundMessage(platform="feishu", chat_id="oc_1", sender_id="ou_owner", is_dm=True,
                           text="/triage checkin off"),
        )
        assert r_c and "关闭" in r_c
        live_cfg = triage.load_triage_config()
        assert live_cfg["model"] == "fast-track-1"
        assert live_cfg["timeout_s"] == 9.0
        assert live_cfg["proactive_checkin_s"] == 0.0

        # Real WorkerManager.spawn signature matches the kwargs used by GatewayManager.
        import inspect
        from freehand.assistant.workers import WorkerManager
        sig_params = inspect.signature(WorkerManager.spawn).parameters
        for needed in ("title", "origin_platform", "origin_chat_id", "origin_reply_to", "origin_session_id",
                       "handback"):
            assert needed in sig_params
        assert "prompt" in sig_params

        # Real Controller + FakeChat flushes [harness] [Side Q&A handled while busy] strictly after turn ends.
        session.save_setting("provider", "openai-chat")
        session.save_setting("model", "mock-chat")
        session.save_setting("api_base", srv.url)
        r1 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_1", sender_id="ou_owner", is_dm=True,
            text="执行一个慢任务", message_id="om_r1",
        ))
        assert r1["status"] == "started"
        assert entered.wait(timeout=5.0)
        canon = hub.ensure_assistant_session()
        canon.asked_at = time.time() - 10.0

        r2 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_1", sender_id="ou_owner", is_dm=True,
            text="先帮我答个小问题", message_id="om_r2",
        ))
        assert r2["status"] == "triaging"
        wait_until(lambda: any("侧通道先答复完毕" in m.text for m in adapter.sent), timeout=3.0)
        assert not any("[harness] [Side Q&A handled while busy]" in json.dumps(it, ensure_ascii=False)
                       for it in canon.agent.items)

        release.set()
        wait_until(lambda: not canon.busy, timeout=10.0)
        assert any("[harness] [Side Q&A handled while busy]" in json.dumps(it, ensure_ascii=False)
                   for it in canon.agent.items)
        wait_until(lambda: any("MAIN_DONE" in m.text for m in adapter.sent), timeout=5.0)
    finally:
        release.set()
        gw.stop()
        httpd.server_close()
        srv.close()
