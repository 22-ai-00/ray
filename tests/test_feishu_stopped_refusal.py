"""Tests for transparent stopped_refusal Feishu cards and one-click retry/switch-model actions."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from freehand.assistant.providers import FallbackState, ProviderStore
from freehand.gateway.adapters.feishu import FeishuAdapter
from freehand.gateway.feishu_card import (
    build_final_turn_card,
    build_refusal_action_row,
    build_refusal_card,
    format_cot_card_title,
    format_stopped_refusal_notice,
    format_turn_footer,
)
from freehand.gateway.manager import GatewayManager, _extract_refusal_category
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import InboundMessage, OutboundMessage, PlatformAdapter


def _card_buttons(card: dict[str, Any]) -> list[dict[str, Any]]:
    buttons: list[dict[str, Any]] = []
    for elem in card.get("body", {}).get("elements", []):
        if elem.get("tag") == "column_set":
            for col in elem.get("columns", []):
                for ce in col.get("elements", []):
                    if ce.get("tag") == "button":
                        buttons.append(ce)
    return buttons


def test_refusal_labels_and_notice_are_transparent_in_zh_and_en():
    assert "上游安全拦截" in format_turn_footer(status="stopped_refusal", elapsed_s=3.2, model="team-neon", lang="zh")
    assert "Upstream safety filter" in format_turn_footer(
        status="stopped_refusal", elapsed_s=3.2, model="team-neon", lang="en"
    )
    assert format_cot_card_title(status="stopped_refusal", lang="zh") == "上游安全拦截"
    assert format_cot_card_title(status="stopped_refusal", lang="en") == "Upstream safety filter"

    zh_notice = format_stopped_refusal_notice(
        model="team-neon",
        category="unknown",
        alt_model_hint="gpt-6.2-sol",
        has_actions=True,
        lang="zh",
    )
    assert "上游安全分类器" in zh_notice
    assert "并非助手主动拒答" in zh_notice
    assert "`team-neon`" in zh_notice
    assert "unknown" not in zh_notice
    assert "gpt-6.2-sol" in zh_notice
    assert "水印" in zh_notice

    en_notice = format_stopped_refusal_notice(
        model="team-neon",
        category="pii_filter",
        alt_model_hint="gpt-6.2-sol",
        has_actions=False,
        lang="en",
    )
    assert "Blocked by upstream safety classifier" in en_notice
    assert "not the assistant refusing" in en_notice
    assert "`pii_filter`" in en_notice
    assert "/model gpt-6.2-sol" in en_notice

    assert _extract_refusal_category("the model's safety classifier declined this turn (pii); nothing") == "pii"
    assert _extract_refusal_category("the model's safety classifier declined this turn; nothing") == ""


def test_build_refusal_action_row_and_card_schema():
    row = build_refusal_action_row(
        retry_value={"ray_action": "refusal_retry", "refusal_token": "tok1", "chat_id": "oc_1"},
        switch_value={
            "ray_action": "refusal_switch_retry",
            "refusal_token": "tok1",
            "chat_id": "oc_1",
            "target_profile": "alt-sol",
        },
        switch_label="gpt-6.2-sol",
        lang="zh",
    )
    assert row is not None
    card = build_refusal_card(
        "notice text",
        retry_value={"ray_action": "refusal_retry", "refusal_token": "tok1", "chat_id": "oc_1"},
        switch_value={
            "ray_action": "refusal_switch_retry",
            "refusal_token": "tok1",
            "chat_id": "oc_1",
            "target_profile": "alt-sol",
        },
        switch_label="gpt-6.2-sol",
        footer_text="上游安全拦截 · team-neon",
        lang="zh",
    )
    assert card["schema"] == "2.0"
    btns = _card_buttons(card)
    assert len(btns) == 2
    assert btns[0]["name"] == "ray_refusal_retry_btn"
    assert btns[0]["value"]["ray_action"] == "refusal_retry"
    assert btns[0]["behaviors"][0]["type"] == "callback"
    assert btns[1]["name"] == "ray_refusal_switch_btn"
    assert "gpt-6.2-sol" in btns[1]["text"]["content"]
    assert btns[1]["value"]["target_profile"] == "alt-sol"

    # Retry-only row when no alternate fallback profile exists.
    retry_only_card = build_refusal_card(
        "notice",
        retry_value={"ray_action": "refusal_retry", "refusal_token": "tok2", "chat_id": "oc_1"},
        switch_value=None,
        lang="en",
    )
    btns2 = _card_buttons(retry_only_card)
    assert len(btns2) == 1
    assert btns2[0]["text"]["content"] == "🔄 Retry turn"

    # build_final_turn_card preserves extra_elements before footer.
    cards, _ = build_final_turn_card("hello", extra_elements=[row], footer_text="foot")
    elems = cards[0]["body"]["elements"]
    assert elems[-2]["tag"] == "column_set"
    assert elems[-1]["tag"] == "markdown"
    assert "foot" in elems[-1]["content"]


def test_feishu_adapter_refusal_callbacks_owner_gate_and_toasts(tmp_path: Path):
    calls: list[dict[str, Any]] = []
    outcome: dict[str, Any] = {"ok": True, "authorized": True, "started": True, "model": "gpt-6.2-sol"}

    def _on_refusal(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return dict(outcome)

    adapter = FeishuAdapter(
        {"app_id": "cli_test", "app_secret": "sec_test"},
        owner_checker=lambda uid: uid == "ou_owner",
        on_refusal_action=_on_refusal,
        home_root=tmp_path,
    )

    def _event(op_id: str, action: str, target_profile: str = "") -> dict[str, Any]:
        val: dict[str, Any] = {
            "ray_action": action,
            "refusal_token": "tok_abc",
            "chat_id": "oc_chat1",
        }
        if target_profile:
            val["target_profile"] = target_profile
        return {
            "event": {
                "operator": {"open_id": op_id},
                "context": {"open_chat_id": "oc_chat1", "open_message_id": "om_card1"},
                "action": {"value": val},
            }
        }

    # Non-owner is rejected before handler is invoked.
    res_unauth = adapter.handle_card_action_dict(_event("ou_stranger", "refusal_retry"))
    assert res_unauth["toast"]["type"] == "error"
    assert not calls

    # Owner retry succeeds.
    res_retry = adapter.handle_card_action_dict(_event("ou_owner", "refusal_retry"))
    assert res_retry["toast"]["type"] == "info"
    assert len(calls) == 1 and calls[0]["action"] == "refusal_retry" and calls[0]["refusal_token"] == "tok_abc"

    # Owner switch & retry returns success toast mentioning switched model.
    res_sw = adapter.handle_card_action_dict(_event("ou_owner", "refusal_switch_retry", "cliproxy-sol"))
    assert res_sw["toast"]["type"] == "success"
    assert "gpt-6.2-sol" in res_sw["toast"]["content"]
    assert calls[-1]["target_profile"] == "cliproxy-sol"

    # Busy / expired / profile_not_found toasts.
    outcome = {"ok": False, "authorized": True, "started": False, "reason": "busy"}
    assert adapter.handle_card_action_dict(_event("ou_owner", "refusal_retry"))["toast"]["type"] == "warning"

    outcome = {"ok": False, "authorized": True, "started": False, "reason": "expired"}
    assert adapter.handle_card_action_dict(_event("ou_owner", "refusal_retry"))["toast"]["type"] == "info"

    outcome = {"ok": False, "authorized": True, "started": False, "reason": "profile_not_found"}
    assert adapter.handle_card_action_dict(_event("ou_owner", "refusal_switch_retry", "missing"))["toast"]["type"] == "error"


class _FakeController:
    def __init__(self, session_id: str = "sess_1", model: str = "team-neon") -> None:
        self.dir = SimpleNamespace(name=session_id)
        self.lock = threading.Lock()
        self.listeners: list[Any] = []
        self.busy = False
        self.agent = SimpleNamespace(cfg={"model": model})
        self.sent: list[dict[str, Any]] = []
        self.applied_profiles: list[dict[str, Any]] = []

    def send(
        self,
        text: str,
        *,
        images: list[dict[str, Any]] | None = None,
        mode: str = "steer",
        source: str = "",
        origin: dict[str, Any] | None = None,
    ) -> str:
        self.sent.append({"text": text, "images": list(images or []), "mode": mode, "source": source, "origin": origin})
        return "started"

    def apply_provider_profile(self, overrides: dict[str, Any]) -> dict[str, Any]:
        self.applied_profiles.append(dict(overrides))
        if overrides.get("model"):
            self.agent.cfg["model"] = overrides["model"]
        return {"deferred": False}

    def emit(self, ev: dict[str, Any]) -> None:
        with self.lock:
            ls = list(self.listeners)
        for fn in ls:
            fn(ev)


class _FakeFeishuLiveAdapter(PlatformAdapter):
    platform = "feishu"
    supports_live_turn_card = True

    def __init__(self) -> None:
        self.sent_messages: list[OutboundMessage] = []
        self.interactive_cards: list[tuple[str, dict[str, Any], str | None]] = []
        self.cot_finalized: list[dict[str, Any]] = []
        self.turn_finalized: list[dict[str, Any]] = []

    def start(self, on_message: Any) -> None:
        pass

    def stop(self) -> None:
        pass

    def status(self) -> dict[str, Any]:
        return {"connected": True}

    def send(self, msg: OutboundMessage) -> str:
        self.sent_messages.append(msg)
        return f"om_txt_{len(self.sent_messages)}"

    def send_interactive_card(self, chat_id: str, card: dict[str, Any], *, reply_to: str | None = None) -> str:
        self.interactive_cards.append((chat_id, card, reply_to))
        return f"om_card_{len(self.interactive_cards)}"

    def create_turn_card(self, chat_id: str, initial_text: str = '', **kwargs: Any) -> dict[str, Any]:
        return {"message_id": "om_cot_1", "chat_id": chat_id}

    def start_cot_card(self, chat_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"message_id": "om_cot_1", "chat_id": chat_id}

    def update_cot_card(self, handle: dict[str, Any], **kwargs: Any) -> None:
        pass

    def finalize_cot_card(self, handle: dict[str, Any], **kwargs: Any) -> None:
        self.cot_finalized.append(dict(kwargs))

    def start_turn_card(self, chat_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"message_id": "om_turn_1", "chat_id": chat_id}

    def update_turn_card(self, handle: dict[str, Any], **kwargs: Any) -> None:
        pass

    def finalize_turn_card(self, handle: dict[str, Any], **kwargs: Any) -> list[str]:
        self.turn_finalized.append(dict(kwargs))
        return ["om_turn_1"]


def _build_gateway_with_providers(tmp_path: Path, *, display_mode: str = "cot") -> tuple[
    GatewayManager, _FakeController, _FakeFeishuLiveAdapter, ProviderStore, FallbackState
]:
    store = ChannelStore(path=tmp_path / "channels.json")
    store.allow_owner("feishu", "ou_owner")

    pstore = ProviderStore(path=tmp_path / "providers.json")
    pstore.add_profile(
        "cliproxy-team-neon",
        protocol="openai-chat",
        api_base="http://127.0.0.1:8317/v1",
        model="team-neon",
        api_key="sk-test-1",
        activate=True,
    )
    pstore.add_profile(
        "cliproxy-gpt-6.2-sol",
        protocol="openai-chat",
        api_base="http://127.0.0.1:8317/v1",
        model="gpt-6.2-sol",
        api_key="sk-test-2",
        activate=False,
    )
    pstore.set_fallbacks(["cliproxy-gpt-6.2-sol"])

    fb_state = FallbackState()
    ctrl = _FakeController(session_id="sess_1", model="team-neon")
    hub = SimpleNamespace(
        controllers={"sess_1": ctrl},
        providers=pstore,
        fallback_state=fb_state,
        url="",
        token="",
        expand=lambda _c, text: text,
        ensure_assistant_session=lambda reset=False: ctrl,
    )
    adapter = _FakeFeishuLiveAdapter()
    mgr = GatewayManager(hub, store=store, adapters={"feishu": adapter}, debounce_s=0.0, busy_triage=False)
    return mgr, ctrl, adapter, pstore, fb_state


def test_e2e_stopped_refusal_cot_card_and_switch_model_retry(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("freehand.gateway.manager.assistant_home.get_display_mode", lambda: "cot")
    monkeypatch.setattr("freehand.gateway.manager.i18n.resolve_language", lambda *a, **kw: "zh")
    mgr, ctrl, adapter, pstore, _ = _build_gateway_with_providers(tmp_path, display_mode="cot")
    inbound = InboundMessage(
        platform="feishu",
        chat_id="oc_dm1",
        sender_id="ou_owner",
        text="帮我查一下截图里的文档",
        message_id="om_in_1",
        is_dm=True,
    )
    mgr.handle_inbound(inbound)
    assert len(ctrl.sent) == 1

    # Simulate tool call + partial text + upstream classifier refusal.
    ctrl.emit({"type": "tool_start", "name": "bash", "args": {"description": "read image"}})
    ctrl.emit({"type": "tool_end", "name": "bash", "ok": True})
    ctrl.emit({"type": "text", "text": "先看下截图内容…"})
    ctrl.emit({
        "type": "turn_end",
        "status": "stopped_refusal",
        "summary": "the model's safety classifier declined this turn; nothing from that response was kept or run",
        "elapsed_s": 2.4,
    })

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not adapter.interactive_cards:
        time.sleep(0.02)

    assert len(adapter.cot_finalized) == 1
    assert adapter.cot_finalized[0]["title"] == "上游安全拦截"
    assert len(adapter.interactive_cards) == 1
    chat_id, card, reply_to = adapter.interactive_cards[0]
    assert chat_id == "oc_dm1"
    assert reply_to == "om_in_1"
    body_md = "\n".join(str(e.get("content") or "") for e in card["body"]["elements"] if e.get("tag") == "markdown")
    assert "先看下截图内容…" in body_md
    assert "上游安全分类器" in body_md
    assert "team-neon" in body_md
    assert "上游安全拦截" in body_md

    btns = _card_buttons(card)
    assert len(btns) == 2
    retry_val = btns[0]["value"]
    switch_val = btns[1]["value"]
    assert retry_val["ray_action"] == "refusal_retry"
    assert switch_val["ray_action"] == "refusal_switch_retry"
    assert switch_val["target_profile"] == "cliproxy-gpt-6.2-sol"

    # Cross-chat tampering fails cleanly without consuming token.
    bad_chat = mgr.handle_refusal_action(
        action="refusal_retry",
        platform="feishu",
        chat_id="oc_other",
        sender_id="ou_owner",
        refusal_token=retry_val["refusal_token"],
    )
    assert bad_chat["reason"] == "chat_mismatch"

    # Busy controller preserves token so owner can retry after turn ends.
    ctrl.busy = True
    busy_res = mgr.handle_refusal_action(
        action="refusal_switch_retry",
        platform="feishu",
        chat_id="oc_dm1",
        sender_id="ou_owner",
        refusal_token=switch_val["refusal_token"],
        target_profile=switch_val["target_profile"],
    )
    assert busy_res["reason"] == "busy"
    ctrl.busy = False

    # Owner clicks Switch & Retry -> switches profile, applies overrides, resends prompt, consumes token.
    ok_res = mgr.handle_refusal_action(
        action="refusal_switch_retry",
        platform="feishu",
        chat_id="oc_dm1",
        sender_id="ou_owner",
        refusal_token=switch_val["refusal_token"],
        target_profile=switch_val["target_profile"],
    )
    assert ok_res["ok"] is True and ok_res["started"] is True
    assert ok_res["switched_to"] == "cliproxy-gpt-6.2-sol"
    assert ok_res["model"] == "gpt-6.2-sol"
    assert pstore.readonly_summary()["active"] == "cliproxy-gpt-6.2-sol"
    assert ctrl.agent.cfg["model"] == "gpt-6.2-sol"
    assert len(ctrl.sent) == 2
    assert "帮我查一下截图里的文档" in ctrl.sent[1]["text"]

    # Second click on already-consumed token returns expired.
    again = mgr.handle_refusal_action(
        action="refusal_retry",
        platform="feishu",
        chat_id="oc_dm1",
        sender_id="ou_owner",
        refusal_token=retry_val["refusal_token"],
    )
    assert again["reason"] == "expired"
    mgr.stop()


def test_e2e_stopped_refusal_verbose_mode_attaches_action_elements(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("freehand.gateway.manager.assistant_home.get_display_mode", lambda: "verbose")
    monkeypatch.setattr("freehand.gateway.manager.i18n.resolve_language", lambda *a, **kw: "zh")
    mgr, ctrl, adapter, pstore, _ = _build_gateway_with_providers(tmp_path, display_mode="verbose")
    # Clear fallbacks to also test retry-only button path.
    pstore.set_fallbacks([])
    mgr.handle_inbound(
        InboundMessage(
            platform="feishu",
            chat_id="oc_dm2",
            sender_id="ou_owner",
            text="再试一次",
            message_id="om_in_2",
            is_dm=True,
        )
    )
    ctrl.emit({
        "type": "turn_end",
        "status": "stopped_refusal",
        "summary": "the model's safety classifier declined this turn; nothing from that response was kept or run",
        "elapsed_s": 1.1,
    })

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not adapter.turn_finalized:
        time.sleep(0.02)

    assert len(adapter.turn_finalized) == 1
    fin = adapter.turn_finalized[0]
    assert "上游安全分类器" in fin["answer_md"]
    assert "上游安全拦截" in fin["footer_text"]
    action_elems = fin.get("action_elements") or []
    assert len(action_elems) == 1
    cols = action_elems[0]["columns"]
    # Only retry button when no fallbacks are configured.
    assert len(cols) == 1
    retry_val = cols[0]["elements"][0]["value"]
    assert retry_val["ray_action"] == "refusal_retry"

    # Clicking Retry resends prompt on same model.
    res = mgr.handle_refusal_action(
        action="refusal_retry",
        platform="feishu",
        chat_id="oc_dm2",
        sender_id="ou_owner",
        refusal_token=retry_val["refusal_token"],
    )
    assert res["ok"] is True and res["started"] is True
    assert len(ctrl.sent) == 2
    assert "再试一次" in ctrl.sent[1]["text"]
    mgr.stop()
