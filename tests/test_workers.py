"""Unit and integration tests for Phase 3 persistent background worker pool and handback."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fake_providers import FakeChat
from freehand import cli, server, session
from freehand.assistant import AssistantHome
from freehand.assistant import home as assistant_home
from freehand.assistant import providers as assistant_providers
from freehand.assistant import workers as workers_mod
from freehand.gateway.adapters.local import LocalAdapter
from freehand.gateway.manager import GatewayManager
from freehand.gateway.security import ChannelStore
from repl_driver import wait_until


def _all_text(body: dict) -> str:
    parts: list[str] = []
    for msg in body.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def _last_user_text(body: dict) -> str:
    for msg in reversed(body.get("messages") or []):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(
                    str(b.get("text") or "") for b in content if isinstance(b, dict)
                )
    return ""


def _user_payload(body: dict) -> str:
    return _last_user_text(body).rsplit("</context>", 1)[-1].strip()


def _hub_req(base: str, token: str, path: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw) if raw.startswith(b"{") else {"text": raw.decode()}


def _start_hub_with_local(tmp_path: Path, *, max_workers: int | None = None):
    httpd, hub = server.make_server(tmp_path, 0, persistent=True)
    if max_workers is not None:
        hub.workers._explicit_max = max_workers
    local = LocalAdapter()
    store = ChannelStore()
    store.allow_owner("local", "owner-1")
    gw = GatewayManager(hub, store=store, adapters={"local": local}, progress_interval_s=999.0)
    hub.gateway = gw
    gw.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, hub, local, base


def _configure_chat(url: str, model: str = "mock-chat") -> None:
    session.save_setting("provider", "openai-chat")
    session.save_setting("model", model)
    session.save_setting("api_base", url)


def test_assistant_info_and_worker_cli_command_invariants():
    info = assistant_home.assistant_info(None)
    assert info["workers"]["exists"] is False
    assert info["workers"]["running"] == 0
    assert info["workers"]["queued"] == 0
    assert info["workers"]["max_concurrent"] == 4
    root = assistant_home._resolve_home_path()
    assert not (root / "workers.sqlite").exists()

    cmd = f"{assistant_home.worker_cli_command()} list --json"
    proc = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"cmd failed ({cmd}): {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["count"] == 0
    assert payload["workers"] == []
    assert not (root / "workers.sqlite").exists()


def test_workers_sqlite_excluded_from_assistant_home_git():
    home = AssistantHome()
    home.bootstrap()
    db = home.workers_db_path
    db.write_bytes(b"sqlite-bytes")
    db.with_name("workers.sqlite-wal").write_bytes(b"wal-bytes")
    db.with_name("workers.sqlite-shm").write_bytes(b"shm-bytes")
    res = home.commit_turn(reason="test")
    assert res["committed"] is False
    home.memory_path.write_text("# MEMORY\n- 2026-12-19: worker check\n", encoding="utf-8")
    res2 = home.commit_turn(reason="test")
    assert res2["committed"] is True
    assert not any("workers.sqlite" in f for f in res2["files"])


def test_concurrency_limit_fifo_queue_and_burst_coalesced_handback(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_MAX_WORKERS", "2")
    assert workers_mod.load_max_workers() == 2

    started_order: list[str] = []
    started_lock = threading.Lock()
    active_workers = 0
    max_observed = 0
    gate = threading.Event()
    handback_calls: list[str] = []

    def handler(body):
        nonlocal active_workers, max_observed
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            handback_calls.append(payload)
            return {"content": f"SYNTH_BURST({len(handback_calls)})"}
        for tag in ("TASK_1", "TASK_2", "TASK_3"):
            if tag in payload:
                with started_lock:
                    started_order.append(tag)
                    active_workers += 1
                    max_observed = max(max_observed, active_workers)
                if tag in ("TASK_1", "TASK_2"):
                    gate.wait(timeout=10.0)
                with started_lock:
                    active_workers -= 1
                return {"content": f"DONE_{tag}"}
        return {"content": "UNKNOWN"}

    srv = FakeChat([handler] * 20)
    httpd, hub, local, _base = _start_hub_with_local(tmp_path)
    hub.workers.handback_coalesce_s = 0.35
    try:
        _configure_chat(srv.url)
        w1 = hub.workers.spawn("Run TASK_1", title="T1", cwd=tmp_path)
        w2 = hub.workers.spawn("Run TASK_2", title="T2", cwd=tmp_path)
        w3 = hub.workers.spawn("Run TASK_3", title="T3", cwd=tmp_path)

        assert w1["status"] == "running"
        assert w2["status"] == "running"
        assert w3["status"] == "queued"

        wait_until(lambda: len(started_order) == 2, timeout=10.0)
        assert set(started_order) == {"TASK_1", "TASK_2"}
        assert hub.workers.get_worker(w3["id"])["status"] == "queued"

        gate.set()
        wait_until(
            lambda: all(hub.workers.get_worker(w["id"])["status"] == "completed" for w in (w1, w2, w3)),
            timeout=15.0,
        )
        assert max_observed <= 2
        assert started_order[2] == "TASK_3"

        wait_until(
            lambda: all(hub.workers.get_worker(w["id"])["reported_at"] is not None for w in (w1, w2, w3)),
            timeout=15.0,
        )
        # All 3 completions finished within the coalesce window and share no gateway origin -> reported cleanly once.
        combined = "\n".join(handback_calls)
        for w in (w1, w2, w3):
            assert combined.count(f"Worker `{w['id']}`") == 1
        assert len(handback_calls) <= 2
        # No gateway origin -> nothing spammed to LocalAdapter outbox.
        assert local.outbox() == []
    finally:
        gate.set()
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_cold_start_reconciliation_and_queued_resume(tmp_path):
    # Prepare one session that finished before crash, one mid-turn orphan, and one queued worker.
    done_dir = session.create(tmp_path, interactive=True, web=True)
    (done_dir / "log").mkdir(exist_ok=True)
    (done_dir / "log" / "journal.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "user", "text": "do work"}),
            json.dumps({"kind": "assistant", "text": "RECOVERED_RESULT_OK"}),
            json.dumps({"kind": "turn_end", "status": "replied", "summary": ""}),
        ]) + "\n",
        encoding="utf-8",
    )

    orphan_dir = session.create(tmp_path, interactive=True, web=True)
    (orphan_dir / "log").mkdir(exist_ok=True)
    (orphan_dir / "log" / "journal.jsonl").write_text(
        json.dumps({"kind": "user", "text": "halfway"}) + "\n",
        encoding="utf-8",
    )

    already_reported_dir = session.create(tmp_path, interactive=True, web=True)
    (already_reported_dir / "log").mkdir(exist_ok=True)
    (already_reported_dir / "log" / "journal.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "user", "text": "old task"}),
            json.dumps({"kind": "assistant", "text": "OLD_DONE"}),
            json.dumps({"kind": "turn_end", "status": "replied", "summary": ""}),
        ]) + "\n",
        encoding="utf-8",
    )

    db_path = assistant_home.workers_db_path()
    conn = sqlite3.connect(str(db_path))
    conn.executescript(workers_mod._SCHEMA_SQL)
    now = time.time()
    rows = [
        ("w-done1111", "Done before crash", "p", str(tmp_path), done_dir.name, "running", now - 30, None, None),
        ("w-orph2222", "Mid-turn crash", "p", str(tmp_path), orphan_dir.name, "running", now - 20, None, None),
        ("w-old33333", "Already reported", "p", str(tmp_path), already_reported_dir.name, "completed",
         now - 60, now - 50, now - 45),
        ("w-que44444", "Queued task", "Run RECOVERED_QUEUE", str(tmp_path), "", "queued", now - 10, None, None),
    ]
    conn.executemany(
        """
        INSERT INTO workers (
            id, title, prompt, cwd, session_id, status, created_at, finished_at, reported_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()

    handback_texts: list[str] = []

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            handback_texts.append(payload)
            return {"content": "RECOVERY_HANDBACK_OK"}
        if "RECOVERED_QUEUE" in payload:
            return {"content": "QUEUE_FINISHED_OK"}
        return {"content": "OK"}

    srv = FakeChat([handler] * 10)
    _configure_chat(srv.url)
    httpd, hub, _local, _base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        # make_server already ran reconcile_on_startup()!
        assert hub.workers.get_worker("w-done1111")["status"] == "completed"
        assert "RECOVERED_RESULT_OK" in hub.workers.get_worker("w-done1111")["result_summary"]
        assert hub.workers.get_worker("w-orph2222")["status"] == "interrupted"
        assert "restart" in hub.workers.get_worker("w-orph2222")["error"].lower()

        wait_until(lambda: hub.workers.get_worker("w-que44444")["status"] == "completed", timeout=10.0)
        wait_until(
            lambda: (
                hub.workers.get_worker("w-done1111")["reported_at"] is not None
                and hub.workers.get_worker("w-que44444")["reported_at"] is not None
            ),
            timeout=10.0,
        )
        # Already-reported worker must NOT be handed back again after restart.
        combined = "\n".join(handback_texts)
        assert "w-old33333" not in combined
        assert combined.count("Worker `w-done1111`") == 1
        assert combined.count("Worker `w-que44444`") == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_foreground_isolation_stop_busy_queue_and_single_origin_handback(tmp_path):
    worker_started = threading.Event()
    worker_release = threading.Event()
    fg_entered = threading.Event()
    fg_release = threading.Event()
    events_log: list[str] = []

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            events_log.append("handback")
            return {"content": "PROACTIVE_HANDBACK: WORKER_ARTIFACT_DONE"}
        if "DO_BG_TASK" in payload:
            worker_started.set()
            worker_release.wait(timeout=10.0)
            events_log.append("worker_done")
            return {"content": "WORKER_ARTIFACT_DONE"}
        if "HOLD_FG" in payload:
            fg_entered.set()
            fg_release.wait(timeout=10.0)
            events_log.append("fg_done")
            return {"content": "FG_REPLY_OK"}
        return {"content": "OTHER"}

    srv = FakeChat([handler] * 12)
    httpd, hub, local, _base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        _configure_chat(srv.url)
        # Spawn a worker originating from local:dm-iso.
        w = hub.workers.spawn(
            "DO_BG_TASK",
            title="Isolated worker",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-iso",
            origin_reply_to="msg-orig",
        )
        assert worker_started.wait(timeout=10.0)

        # Hold foreground busy while worker completes!
        fg_req = local.submit(
            {"text": "HOLD_FG", "chat_id": "dm-iso", "sender_id": "owner-1", "message_id": "msg-fg"},
            wait=False,
        )
        assert fg_req["result"]["status"] == "started"
        assert fg_entered.wait(timeout=10.0)

        # Worker finishes while foreground is busy: must queue handback without SessionBusy or interrupting FG.
        worker_release.set()
        wait_until(lambda: hub.workers.get_worker(w["id"])["status"] == "completed", timeout=10.0)
        time.sleep(0.25)
        canonical = hub.ensure_assistant_session()
        assert canonical.busy is True
        assert "fg_done" not in events_log

        # Release foreground turn: FG reply arrives, then queued handback runs and delivers ONCE proactively.
        fg_release.set()
        wait_until(lambda: hub.workers.get_worker(w["id"])["reported_at"] is not None, timeout=15.0)
        wait_until(
            lambda: any("PROACTIVE_HANDBACK" in m["text"] for m in local.outbox("dm-iso") if not m["progress"]),
            timeout=10.0,
        )
        time.sleep(0.2)
        finals = [m["text"] for m in local.outbox("dm-iso") if not m["progress"] and m["text"]]
        assert sum("FG_REPLY_OK" in t for t in finals) == 1
        assert sum("PROACTIVE_HANDBACK" in t for t in finals) == 1
        assert events_log.index("fg_done") < events_log.index("handback")

        # Now start a second worker and run foreground /stop while BOTH run -> worker must NOT be canceled.
        worker_started.clear()
        worker_release.clear()
        fg_entered.clear()
        fg_release.clear()
        w2 = hub.workers.spawn("DO_BG_TASK", title="Survives /stop", cwd=tmp_path)
        assert worker_started.wait(timeout=10.0)
        local.submit({"text": "HOLD_FG", "chat_id": "dm-iso", "sender_id": "owner-1"}, wait=False)
        assert fg_entered.wait(timeout=10.0)
        stop_res = local.submit({"text": "/stop", "chat_id": "dm-iso", "sender_id": "owner-1"}, wait=True)
        assert any(t in stop_res["outbox"][-1]["text"] for t in ("Stop requested", "已请求停止"))
        wait_until(lambda: not canonical.busy, timeout=10.0)
        assert hub.workers.get_worker(w2["id"])["status"] == "running"

        worker_release.set()
        wait_until(lambda: hub.workers.get_worker(w2["id"])["status"] == "completed", timeout=10.0)
    finally:
        worker_release.set()
        fg_release.set()
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_handback_evicted_by_foreground_stop_retries_and_delivers(tmp_path):
    fg_entered = threading.Event()
    fg_release = threading.Event()

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            return {"content": "RETRIED_HANDBACK_OK"}
        if "HOLD_FG" in payload:
            fg_entered.set()
            fg_release.wait(timeout=10.0)
            return {"content": "FG_DONE"}
        if "FAST_BG" in payload:
            return {"content": "FAST_BG_OK"}
        return {"content": "OK"}

    srv = FakeChat([handler] * 10)
    httpd, hub, local, _base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    hub.workers.handback_retry_s = 0.15
    try:
        _configure_chat(srv.url)
        canonical = hub.ensure_assistant_session()
        local.submit({"text": "HOLD_FG", "chat_id": "dm-ev", "sender_id": "owner-1"}, wait=False)
        assert fg_entered.wait(timeout=10.0)

        w = hub.workers.spawn(
            "FAST_BG",
            title="Evicted handback",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-ev",
        )
        wait_until(lambda: hub.workers.get_worker(w["id"])["status"] == "completed", timeout=10.0)
        wait_until(lambda: len(canonical.deferred) == 1, timeout=10.0)

        # /stop clears canonical.deferred -> handback must detect eviction and retry automatically.
        local.submit({"text": "/stop", "chat_id": "dm-ev", "sender_id": "owner-1"}, wait=True)
        fg_release.set()
        wait_until(lambda: hub.workers.get_worker(w["id"])["reported_at"] is not None, timeout=15.0)
        assert hub.workers.get_worker(w["id"])["report_attempts"] >= 2
        wait_until(
            lambda: any("RETRIED_HANDBACK_OK" in m["text"] for m in local.outbox("dm-ev") if not m["progress"]),
            timeout=10.0,
        )
    finally:
        fg_release.set()
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_worker_send_cancel_and_max_turns_override(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            return {"content": "HB_OK"}
        if "LOOP_FOREVER" in _all_text(body):
            return {"tool_calls": [("bash", {"command": "echo tick"})]}
        if "HOLD_CANCEL" in payload:
            entered.set()
            release.wait(timeout=10.0)
            return {"content": "SHOULD_STOP"}
        if "STEP_TWO" in payload:
            return {"content": "RESUMED_OK"}
        if "FIRST_STEP" in payload:
            return {"content": "FIRST_OK"}
        if "HOLD_SLOT" in payload:
            entered.set()
            release.wait(timeout=10.0)
            return {"content": "SLOT_DONE"}
        return {"content": "OK"}

    srv = FakeChat([handler] * 25)
    httpd, hub, _local, base = _start_hub_with_local(tmp_path, max_workers=1)
    hub.workers.handback_coalesce_s = 0.05
    try:
        _configure_chat(srv.url)

        # 1. Resume a finished worker via HTTP /send (reuses session_id, increments run_generation).
        st, spawned = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "FIRST_STEP",
            "title": "Send test",
            "cwd": str(tmp_path),
        })
        assert st == 200
        wid = spawned["id"]
        orig_sid = spawned["session_id"]
        wait_until(lambda: hub.workers.get_worker(wid)["status"] == "completed", timeout=10.0)
        wait_until(lambda: hub.workers.get_worker(wid)["reported_at"] is not None, timeout=10.0)

        st, sent = _hub_req(base, hub.token, f"/api/assistant/workers/{wid}/send", {"message": "STEP_TWO"})
        assert st == 200 and sent["delivery"] == "resumed"
        wait_until(
            lambda: (
                hub.workers.get_worker(wid)["status"] == "completed"
                and hub.workers.get_worker(wid)["run_generation"] == 2
            ),
            timeout=10.0,
        )
        rec = hub.workers.get_worker(wid)
        assert rec["session_id"] == orig_sid
        assert "RESUMED_OK" in rec["result_summary"]

        # 2. Cancel queued worker while slot is occupied, then cancel running worker.
        st, holder = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "HOLD_CANCEL",
            "title": "Holder",
            "cwd": str(tmp_path),
        })
        assert st == 200 and entered.wait(timeout=10.0)
        st, queued = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "NEVER_RUN",
            "title": "Queued",
            "cwd": str(tmp_path),
        })
        assert st == 200 and queued["status"] == "queued"

        st, c_q = _hub_req(base, hub.token, f"/api/assistant/workers/{queued['id']}/cancel", {})
        assert st == 200 and c_q["canceled"] is True and c_q["worker"]["status"] == "canceled"

        st, c_r = _hub_req(base, hub.token, f"/api/assistant/workers/{holder['id']}/cancel", {})
        assert st == 200 and c_r["canceled"] is True
        release.set()
        wait_until(lambda: hub.workers.get_worker(holder["id"])["status"] == "canceled", timeout=10.0)

        # 3. max_turns per-worker override is enforced by worker session.
        st, capped = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "LOOP_FOREVER",
            "title": "Turn cap",
            "cwd": str(tmp_path),
            "max_turns": 1,
        })
        assert st == 200
        wait_until(lambda: hub.workers.get_worker(capped["id"])["status"] == "failed", timeout=10.0)
        assert "max_turns=1" in hub.workers.get_worker(capped["id"])["error"]
    finally:
        release.set()
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_origin_propagation_via_bash_cli_and_gateway_workers_commands(tmp_path, capsys):
    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            return {"content": "ORIGIN_HANDBACK_OK"}
        if "SPAWN_VIA_CLI" in _all_text(body) and any(m.get("role") == "tool" for m in body.get("messages") or []):
            return {"content": "SPAWNED_PROMPTLY"}
        if "SPAWN_VIA_CLI" in payload:
            spawn_cmd = (
                f"{assistant_home.worker_cli_command()} spawn "
                f"'DO_CHILD_JOB' --title 'CLI child' --cwd {tmp_path} --json"
            )
            return {"tool_calls": [("bash", {"command": spawn_cmd})]}
        if "DO_CHILD_JOB" in payload:
            return {"content": "CHILD_JOB_FINISHED"}
        return {"content": "OK"}

    srv = FakeChat([handler] * 12)
    httpd, hub, local, _base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        _configure_chat(srv.url)
        # Foreground turn spawns a worker via login-shell `worker_cli_command()`; origin inherits from FREEHAND_SESSION.
        res = local.submit(
            {
                "text": "SPAWN_VIA_CLI",
                "chat_id": "dm-origin",
                "sender_id": "owner-1",
                "message_id": "msg-origin-1",
            },
            wait=True,
            timeout=20,
        )
        assert res["result"]["status"] == "started"
        assert any("SPAWNED_PROMPTLY" in m["text"] for m in res["outbox"] if not m["progress"])

        listed = hub.workers.list_workers(limit=10)["workers"]
        assert len(listed) == 1
        child = listed[0]
        assert child["origin_platform"] == "local"
        assert child["origin_chat_id"] == "dm-origin"
        assert child["origin_reply_to"] == "msg-origin-1"

        wait_until(lambda: hub.workers.get_worker(child["id"])["status"] == "completed", timeout=10.0)
        wait_until(
            lambda: any("ORIGIN_HANDBACK_OK" in m["text"] for m in local.outbox("dm-origin") if not m["progress"]),
            timeout=10.0,
        )

        # Gateway /workers and /status commands run in Python with zero extra LLM calls.
        before = len(srv.requests)
        st_cmd = local.submit({"text": "/status", "chat_id": "dm-origin", "sender_id": "owner-1"}, wait=True)
        assert any(t in st_cmd["outbox"][-1]["text"] for t in ("Workers:", "后台 Worker"))

        wk_cmd = local.submit({"text": "/workers", "chat_id": "dm-origin", "sender_id": "owner-1"}, wait=True)
        assert child["id"] in wk_cmd["outbox"][-1]["text"]

        wk_st = local.submit(
            {"text": f"/workers status {child['id']}", "chat_id": "dm-origin", "sender_id": "owner-1"},
            wait=True,
        )
        assert "completed" in wk_st["outbox"][-1]["text"]

        wk_c = local.submit(
            {"text": f"/workers cancel {child['id']}", "chat_id": "dm-origin", "sender_id": "owner-1"},
            wait=True,
        )
        wk_c_txt = wk_c["outbox"][-1]["text"]
        assert "already `completed`" in wk_c_txt or "已处于 `completed`" in wk_c_txt
        assert len(srv.requests) == before

        # CLI `freehand worker result <id> --json` works cleanly too.
        rc = cli.main(["worker", "result", child["id"], "--json"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["id"] == child["id"] and out["status"] == "completed"
        assert "CHILD_JOB_FINISHED" in out["result_text"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_worker_handback_policy_helpers_and_validation():
    assert workers_mod.normalize_handback_mode(None) == "always"
    assert workers_mod.normalize_handback_mode("") == "always"
    assert workers_mod.normalize_handback_mode("ALWAYS") == "always"
    assert workers_mod.normalize_handback_mode("on_error") == "on_error"
    assert workers_mod.normalize_handback_mode("on-error") == "on_error"
    assert workers_mod.normalize_handback_mode("never") == "never"

    for bad in ("quiet", "sometimes", True, False, 123):
        with pytest.raises(workers_mod.WorkerError):
            workers_mod.normalize_handback_mode(bad)

    assert workers_mod.should_handback("always", "completed") is True
    assert workers_mod.should_handback("always", "failed") is True
    assert workers_mod.should_handback("always", "canceled") is True
    assert workers_mod.should_handback("always", "interrupted") is False

    assert workers_mod.should_handback("on_error", "completed") is False
    assert workers_mod.should_handback("on_error", "canceled") is False
    assert workers_mod.should_handback("on_error", "interrupted") is False
    assert workers_mod.should_handback("on_error", "failed") is True

    for st in ("completed", "failed", "canceled", "interrupted"):
        assert workers_mod.should_handback("never", st) is False


def test_worker_handback_modes_quiet_failure_cancel_and_piggyback_isolation(tmp_path, capsys):
    handback_payloads: list[str] = []

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            handback_payloads.append(payload)
            return {"content": "HANDBACK_DELIVERED"}
        if "QUIET_OK_TASK" in payload:
            return {"content": "QUIET_WORK_DONE"}
        if "ALWAYS_OK_TASK" in payload:
            return {"content": "ALWAYS_WORK_DONE"}
        if "FAIL_ON_ERROR_TASK" in payload:
            return {
                "content": "",
                "tool_calls": [
                    ("bash", {"command": "echo step1", "description": "step1"})
                ],
            }
        if "FAIL_NEVER_TASK" in payload:
            return {
                "content": "",
                "tool_calls": [
                    ("bash", {"command": "echo step2", "description": "step2"})
                ],
            }
        if "HOLD_CANCEL_TASK" in payload:
            return {
                "content": "",
                "tool_calls": [
                    ("bash", {"command": "sleep 30", "description": "hold"})
                ],
            }
        return {"content": "DONE"}

    srv = FakeChat([handler] * 25)
    httpd, hub, local, base = _start_hub_with_local(tmp_path, max_workers=1)
    hub.workers.handback_coalesce_s = 0.05
    try:
        _configure_chat(srv.url)
        (assistant_home._resolve_home_path() / "hub.json").write_text(
            json.dumps({"url": base, "token": hub.token, "pid": 1}),
            encoding="utf-8",
        )
        local.submit({"text": "/help", "chat_id": "dm-quiet", "sender_id": "owner-1"}, wait=True, timeout=10)
        initial_msgs = len(local.outbox("dm-quiet"))

        # 1. on_error worker completing stays completely silent (zero handback, zero DM).
        w_quiet = hub.workers.spawn(
            "QUIET_OK_TASK",
            title="Quiet OK",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="on_error",
        )
        wait_until(lambda: hub.workers.get_worker(w_quiet["id"])["status"] == "completed", timeout=10.0)
        time.sleep(0.2)
        rec_q = hub.workers.get_worker(w_quiet["id"])
        assert rec_q["handback"] == "on_error"
        assert rec_q["reported_at"] is None
        assert "QUIET_WORK_DONE" in rec_q["result_summary"]
        assert handback_payloads == []
        assert len(local.outbox("dm-quiet")) == initial_msgs

        # 2. A subsequent always worker triggers handback ONLY for itself (never piggybacks w_quiet).
        w_always = hub.workers.spawn(
            "ALWAYS_OK_TASK",
            title="Always OK",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="always",
        )
        wait_until(lambda: hub.workers.get_worker(w_always["id"])["reported_at"] is not None, timeout=10.0)
        assert len(handback_payloads) == 1
        assert w_always["id"] in handback_payloads[0]
        assert w_quiet["id"] not in handback_payloads[0]
        assert hub.workers.get_worker(w_quiet["id"])["reported_at"] is None

        # 2b. Resuming a quiet worker preserves handback="on_error" across run generations.
        resumed = hub.workers.send(w_quiet["id"], "QUIET_OK_TASK follow-up")
        assert resumed["delivery"] == "resumed"
        wait_until(
            lambda: (
                hub.workers.get_worker(w_quiet["id"])["run_generation"] == 2
                and hub.workers.get_worker(w_quiet["id"])["status"] == "completed"
            ),
            timeout=10.0,
        )
        time.sleep(0.2)
        assert hub.workers.get_worker(w_quiet["id"])["handback"] == "on_error"
        assert hub.workers.get_worker(w_quiet["id"])["reported_at"] is None
        assert len(handback_payloads) == 1

        # 3. on_error worker failing DOES surface failure via [worker-handback] + DM.
        dm_before_fail = len(local.outbox("dm-quiet"))
        w_fail = hub.workers.spawn(
            "FAIL_ON_ERROR_TASK",
            title="Quiet Fail",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="on_error",
            max_turns=1,
        )
        wait_until(lambda: hub.workers.get_worker(w_fail["id"])["status"] == "failed", timeout=10.0)
        wait_until(lambda: hub.workers.get_worker(w_fail["id"])["reported_at"] is not None, timeout=10.0)
        assert any(w_fail["id"] in p for p in handback_payloads)
        wait_until(lambda: len(local.outbox("dm-quiet")) > dm_before_fail, timeout=10.0)

        # 4. never worker failing stays silent (zero handback, zero extra DM).
        hb_before_never = len(handback_payloads)
        dm_before_never = len(local.outbox("dm-quiet"))
        w_never = hub.workers.spawn(
            "FAIL_NEVER_TASK",
            title="Never Fail",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="never",
            max_turns=1,
        )
        wait_until(lambda: hub.workers.get_worker(w_never["id"])["status"] == "failed", timeout=10.0)
        time.sleep(0.2)
        assert hub.workers.get_worker(w_never["id"])["reported_at"] is None
        assert len(handback_payloads) == hb_before_never
        assert len(local.outbox("dm-quiet")) == dm_before_never

        # 5. Canceling queued and running on_error workers stays silent.
        w_run = hub.workers.spawn(
            "HOLD_CANCEL_TASK",
            title="Hold Cancel",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="on_error",
        )
        w_queued = hub.workers.spawn(
            "QUIET_OK_TASK",
            title="Queued Cancel",
            cwd=tmp_path,
            origin_platform="local",
            origin_chat_id="dm-quiet",
            handback="on_error",
        )
        hub.workers.cancel(w_queued["id"])
        assert hub.workers.get_worker(w_queued["id"])["status"] == "canceled"
        wait_until(lambda: hub.workers.get_worker(w_run["id"])["status"] == "running", timeout=5.0)
        hub.workers.cancel(w_run["id"])
        wait_until(lambda: hub.workers.get_worker(w_run["id"])["status"] == "canceled", timeout=10.0)
        time.sleep(0.2)
        assert len(handback_payloads) == hb_before_never
        assert hub.workers.get_worker(w_queued["id"])["reported_at"] is None
        assert hub.workers.get_worker(w_run["id"])["reported_at"] is None

        # 6. HTTP API rejects invalid handback mode (400) and accepts valid modes.
        st_bad, _ = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "QUIET_OK_TASK",
            "cwd": str(tmp_path),
            "handback": "bogus",
        })
        assert st_bad == 400
        st_bool, _ = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "QUIET_OK_TASK",
            "cwd": str(tmp_path),
            "handback": False,
        })
        assert st_bool == 400

        # 7. CLI `worker spawn --quiet`, `--handback never`, conflict check, and `worker status`.
        rc_conflict = cli.main(["worker", "spawn", "QUIET_OK_TASK", "--quiet", "--handback", "always", "--json"])
        assert rc_conflict == 2
        capsys.readouterr()

        rc_q = cli.main(["worker", "spawn", "QUIET_OK_TASK", "--cwd", str(tmp_path), "--quiet", "--json"])
        assert rc_q == 0
        cli_w = json.loads(capsys.readouterr().out)
        assert cli_w["handback"] == "on_error"
        wait_until(lambda: hub.workers.get_worker(cli_w["id"])["status"] == "completed", timeout=10.0)

        rc_st = cli.main(["worker", "status", cli_w["id"]])
        assert rc_st == 0
        assert "Handback: on_error" in capsys.readouterr().out
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_worker_handback_reconcile_and_legacy_db_migration(tmp_path):
    # Create a legacy pre-migration workers.sqlite WITHOUT the `handback` column.
    db_path = assistant_home.workers_db_path()
    legacy_sql = """
    CREATE TABLE workers (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        prompt TEXT NOT NULL,
        pending_input TEXT NOT NULL DEFAULT '',
        cwd TEXT NOT NULL,
        session_id TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        origin_platform TEXT NOT NULL DEFAULT '',
        origin_chat_id TEXT NOT NULL DEFAULT '',
        origin_reply_to TEXT NOT NULL DEFAULT '',
        origin_session_id TEXT NOT NULL DEFAULT '',
        model TEXT,
        provider TEXT,
        max_turns INTEGER,
        max_cost_usd REAL,
        result_summary TEXT NOT NULL DEFAULT '',
        error TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        reported_at REAL,
        report_attempts INTEGER NOT NULL DEFAULT 0,
        run_generation INTEGER NOT NULL DEFAULT 1
    );
    """
    now = time.time()
    conn = sqlite3.connect(str(db_path))
    conn.executescript(legacy_sql)
    conn.execute(
        """
        INSERT INTO workers (id, title, prompt, cwd, status, created_at, finished_at, reported_at)
        VALUES ('w-leg11111', 'Legacy worker', 'p', ?, 'completed', ?, ?, ?)
        """,
        (str(tmp_path), now - 60, now - 50, now - 45),
    )
    conn.commit()
    conn.close()

    # Strictly read-only helpers must work on the unmigrated DB and default new columns safely.
    ro_rec = workers_mod.readonly_get("w-leg11111", db_path)
    assert ro_rec is not None and ro_rec["handback"] == "always"
    assert ro_rec["profile"] is None and ro_rec["worktree_path"] == ""
    assert ro_rec["worktree_branch"] == "" and ro_rec["source_repo"] == ""
    ro_list = workers_mod.readonly_list(db_path)
    assert ro_list["workers"][0]["handback"] == "always"
    assert ro_list["workers"][0]["worktree_path"] == ""
    ro_sum = workers_mod.readonly_summary(db_path)
    assert ro_sum["recent"][0]["handback"] == "always"
    assert ro_sum["recent"][0]["worktree_branch"] == ""

    # Prepare sessions for cold-start reconciliation across handback modes.
    ok_dir = session.create(tmp_path, interactive=True, web=True)
    (ok_dir / "log").mkdir(exist_ok=True)
    (ok_dir / "log" / "journal.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "user", "text": "quiet ok"}),
            json.dumps({"kind": "assistant", "text": "QUIET_CRASH_RECOVERED_OK"}),
            json.dumps({"kind": "turn_end", "status": "replied", "summary": ""}),
        ]) + "\n",
        encoding="utf-8",
    )

    fail_on_err_dir = session.create(tmp_path, interactive=True, web=True)
    (fail_on_err_dir / "log").mkdir(exist_ok=True)
    (fail_on_err_dir / "log" / "journal.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "user", "text": "quiet fail"}),
            json.dumps({"kind": "turn_end", "status": "error", "summary": "BOOM_ON_ERROR"}),
        ]) + "\n",
        encoding="utf-8",
    )

    fail_never_dir = session.create(tmp_path, interactive=True, web=True)
    (fail_never_dir / "log").mkdir(exist_ok=True)
    (fail_never_dir / "log" / "journal.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "user", "text": "never fail"}),
            json.dumps({"kind": "turn_end", "status": "error", "summary": "BOOM_NEVER"}),
        ]) + "\n",
        encoding="utf-8",
    )

    # First open via WorkerManager migrates the schema cleanly.
    wm_init = workers_mod.WorkerManager(None, db_path=db_path)
    migrated_rec = wm_init.get_worker("w-leg11111")
    assert migrated_rec["handback"] == "always"
    assert migrated_rec["profile"] is None and migrated_rec["worktree_path"] == ""
    with sqlite3.connect(str(db_path)) as chk_conn:
        cols = {str(r[1]) for r in chk_conn.execute("PRAGMA table_info(workers)").fetchall()}
    assert {"handback", "profile", "worktree_path", "worktree_branch", "source_repo"}.issubset(cols)

    conn = sqlite3.connect(str(db_path))
    conn.executemany(
        """
        INSERT INTO workers (id, title, prompt, cwd, session_id, status, handback, created_at)
        VALUES (?, ?, 'p', ?, ?, 'running', ?, ?)
        """,
        [
            ("w-qok11111", "Quiet OK crash", str(tmp_path), ok_dir.name, "on_error", now - 30),
            ("w-qfl22222", "Quiet fail crash", str(tmp_path), fail_on_err_dir.name, "on_error", now - 20),
            ("w-nfl33333", "Never fail crash", str(tmp_path), fail_never_dir.name, "never", now - 10),
        ],
    )
    conn.commit()
    conn.close()

    handback_texts: list[str] = []

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            handback_texts.append(payload)
            return {"content": "RECONCILE_FAIL_ONLY_OK"}
        return {"content": "OK"}

    srv = FakeChat([handler] * 6)
    _configure_chat(srv.url)
    httpd, hub, _local, _base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        assert hub.workers.get_worker("w-qok11111")["status"] == "completed"
        assert hub.workers.get_worker("w-qfl22222")["status"] == "failed"
        assert hub.workers.get_worker("w-nfl33333")["status"] == "failed"

        wait_until(lambda: hub.workers.get_worker("w-qfl22222")["reported_at"] is not None, timeout=10.0)
        time.sleep(0.2)
        combined = "\n".join(handback_texts)
        assert "w-qfl22222" in combined
        assert "w-qok11111" not in combined
        assert "w-nfl33333" not in combined
        assert hub.workers.get_worker("w-qok11111")["reported_at"] is None
        assert hub.workers.get_worker("w-nfl33333")["reported_at"] is None
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    (repo_dir / "README.md").write_text("initial\n", encoding="utf-8")
    (repo_dir / "sub").mkdir()
    (repo_dir / "sub" / "hello.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial commit"], cwd=str(repo_dir), check=True)
    return repo_dir


def test_resolve_profile_overrides_and_validate_profile_exists(tmp_path, monkeypatch):
    home_root = tmp_path / "home"
    home_root.mkdir()

    # No providers.json yet -> clear error mentioning (none configured).
    with pytest.raises(assistant_providers.ProviderError, match=r"\(none configured\)"):
        assistant_providers.validate_profile_exists("missing", home_root=home_root)
    with pytest.raises(assistant_providers.ProviderError, match=r"\(none configured\)"):
        assistant_providers.resolve_profile_overrides("missing", home_root=home_root)

    store = assistant_providers.ProviderStore(home_root=home_root)
    dummy_key = "dummy-worker-key-987654"
    store.add_profile(
        "deepseek-alt",
        protocol="openai-chat",
        api_base="https://alt.example.test/v1",
        model="deepseek-chat",
        effort="high",
        api_key=dummy_key,
    )
    store.add_profile("codex-sub", preset="codex-sub", effort="medium")

    with pytest.raises(assistant_providers.ProviderError) as exc_info:
        assistant_providers.resolve_profile_overrides("nope", home_root=home_root)
    assert "codex-sub" in str(exc_info.value)
    assert "deepseek-alt" in str(exc_info.value)

    assert assistant_providers.validate_profile_exists("  DEEPSEEK-ALT ", home_root=home_root) == "deepseek-alt"

    ov = assistant_providers.resolve_profile_overrides("deepseek-alt", home_root=home_root)
    assert ov["provider"] == "openai-chat"
    assert ov["api_base"] == "https://alt.example.test/v1"
    assert ov["model"] == "deepseek-chat"
    assert ov["reasoning_effort"] == "high"
    assert ov["api_key_env"] == "FREEHAND_PROFILE_KEY_DEEPSEEK_ALT"
    assert dummy_key not in json.dumps(ov)

    ov_override = assistant_providers.resolve_profile_overrides(
        "deepseek-alt",
        home_root=home_root,
        model="deepseek-reasoner",
    )
    assert ov_override["model"] == "deepseek-reasoner"

    # validate_profile_exists must NOT start or resolve any subscription bridge.
    from freehand.assistant import sub_bridge

    def _boom(*_a, **_kw):
        raise AssertionError("bridge should not be started during validation")

    monkeypatch.setattr(sub_bridge, "resolve_bridge_endpoint", _boom)
    assert assistant_providers.validate_profile_exists("codex-sub", home_root=home_root) == "codex-sub"

    # Explicit bridge credentials work with start_bridge=False and normalize model overrides.
    monkeypatch.undo()
    bridge_ov = assistant_providers.resolve_profile_overrides(
        "codex-sub",
        home_root=home_root,
        model="gpt-5.4",
        bridge_url="http://127.0.0.1:19999/api/bridge/v1",
        bridge_token="dummy-bridge-token-123",
        start_bridge=False,
    )
    assert bridge_ov["provider"] == "openai-chat"
    assert bridge_ov["profile_auth"] == "subscription_bridge"
    assert bridge_ov["api_base"] == "http://127.0.0.1:19999/api/bridge/v1"
    assert bridge_ov["model"] == "codex-sub/gpt-5.4"
    assert bridge_ov["reasoning_effort"] == "medium"
    assert bridge_ov["request_extra"] == {"freehand_bridge": {"profile": "codex-sub", "effort": "medium"}}


def test_worker_spawn_profile_routing_override_and_secret_safety(tmp_path, capsys):
    srv_primary = FakeChat([{"content": "FROM_PRIMARY"}] * 6)
    srv_secondary = FakeChat([{"content": "FROM_SECONDARY"}] * 6)
    httpd, hub, _local, base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        dummy_primary_key = "dummy-primary-key-111111"
        dummy_secondary_key = "dummy-worker-key-987654"
        hub.providers.add_profile(
            "primary",
            protocol="openai-chat",
            api_base=srv_primary.url,
            model="primary-model",
            effort="high",
            api_key=dummy_primary_key,
            activate=True,
        )
        hub.providers.add_profile(
            "secondary",
            protocol="openai-chat",
            api_base=srv_secondary.url,
            model="secondary-model",
            effort="low",
            api_key=dummy_secondary_key,
        )
        # Even when secondary is in fallbacks, an explicit --profile secondary worker must stay pinned to secondary.
        hub.providers.set_fallbacks(["secondary"])

        st, spawned = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "RUN_ON_SECONDARY",
            "title": "Profile worker",
            "cwd": str(tmp_path),
            "profile": "secondary",
            "handback": "never",
        })
        assert st == 200
        wid = spawned["id"]
        assert spawned["worker"]["profile"] == "secondary"
        assert dummy_secondary_key not in json.dumps(spawned)

        wait_until(lambda: hub.workers.get_worker(wid)["status"] == "completed", timeout=10.0)
        rec = hub.workers.get_worker(wid)
        assert "FROM_SECONDARY" in rec["result_summary"]
        assert len(srv_primary.requests) == 0
        assert len(srv_secondary.requests) == 1
        assert srv_secondary.requests[0]["model"] == "secondary-model"
        assert srv_secondary.headers[0]["authorization"] == f"Bearer {dummy_secondary_key}"

        cfg = json.loads((session.sessions_dir() / rec["session_id"] / "config.json").read_text(encoding="utf-8"))
        assert cfg["provider"] == "openai-chat"
        assert cfg["api_base"] == srv_secondary.url
        assert cfg["model"] == "secondary-model"
        assert cfg["reasoning_effort"] == "low"
        assert cfg["api_key_env"] == "FREEHAND_PROFILE_KEY_SECONDARY"
        assert dummy_secondary_key not in json.dumps(cfg)

        # --model overrides the profile's default model while keeping the profile's endpoint and key.
        st2, spawned2 = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "RUN_MODEL_OVERRIDE",
            "title": "Override worker",
            "cwd": str(tmp_path),
            "profile": "secondary",
            "model": "secondary-fast-override",
            "handback": "never",
        })
        assert st2 == 200
        wid2 = spawned2["id"]
        wait_until(lambda: hub.workers.get_worker(wid2)["status"] == "completed", timeout=10.0)
        assert srv_secondary.requests[1]["model"] == "secondary-fast-override"

        # Plaintext API key must NEVER appear in workers.sqlite, session metadata, or CLI output.
        db_bytes = hub.workers.db_path.read_bytes()
        assert dummy_secondary_key.encode("utf-8") not in db_bytes
        assert dummy_primary_key.encode("utf-8") not in db_bytes
        sjson = (session.sessions_dir() / rec["session_id"] / "session.json").read_text(encoding="utf-8")
        assert dummy_secondary_key not in sjson

        (assistant_home._resolve_home_path() / "hub.json").write_text(
            json.dumps({"url": base, "token": hub.token, "pid": 1}),
            encoding="utf-8",
        )
        assert cli.main(["worker", "status", wid]) == 0
        out = capsys.readouterr().out
        assert "Profile: secondary" in out
        assert dummy_secondary_key not in out

        # Unknown profile fails loudly with WorkerError and HTTP 400.
        with pytest.raises(workers_mod.WorkerError, match="ghost-prof"):
            hub.workers.spawn("FAIL", cwd=tmp_path, profile="ghost-prof")
        st_bad, err_body = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "FAIL",
            "cwd": str(tmp_path),
            "profile": "ghost-prof",
        })
        assert st_bad == 400
        assert "ghost-prof" in json.dumps(err_body)
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv_primary.close()
        srv_secondary.close()


def test_worker_spawn_worktree_branch_subdir_isolation_and_handback(tmp_path, monkeypatch):
    repo = _init_git_repo(tmp_path / "repo")
    untracked_sub = repo / "untracked_sub"
    untracked_sub.mkdir()
    plain_dir = tmp_path / "not-a-git-repo"
    plain_dir.mkdir()

    home = AssistantHome()
    home.bootstrap()

    handback_payloads: list[str] = []

    def handler(body):
        payload = _user_payload(body)
        if payload.startswith("[worker-handback]"):
            handback_payloads.append(payload)
            return {"content": "WT_HANDBACK_OK"}
        if "EDIT_WORKTREE" in _all_text(body) and any(m.get("role") == "tool" for m in body.get("messages") or []):
            return {"content": "EDITED_ISOLATED_OK"}
        if "EDIT_WORKTREE" in payload:
            return {
                "tool_calls": [
                    ("bash", {"command": "echo modified-in-wt > README.md && echo extra > wt-only.txt"})
                ]
            }
        return {"content": "WT_TASK_OK"}

    srv = FakeChat([handler] * 20)
    httpd, hub, _local, base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        hub.providers.add_profile(
            "coder",
            protocol="openai-chat",
            api_base=srv.url,
            model="coder-model",
            activate=True,
        )

        # 1. Default branch ray/worker-<wid> + isolated worktree file edits do not dirty source repo.
        w1 = hub.workers.spawn("EDIT_WORKTREE", title="WT Edit", cwd=repo, worktree=True, handback="never")
        expected_wt = (hub.workers.db_path.parent / "worktrees" / w1["id"]).resolve()
        assert w1["worktree_path"] == str(expected_wt)
        assert w1["worktree_branch"] == f"ray/worker-{w1['id']}"
        assert w1["source_repo"] == str(repo.resolve())
        assert w1["cwd"] == str(expected_wt)
        assert expected_wt.is_dir()

        wait_until(lambda: hub.workers.get_worker(w1["id"])["status"] == "completed", timeout=15.0)
        assert (expected_wt / "README.md").read_text(encoding="utf-8").strip() == "modified-in-wt"
        assert (expected_wt / "wt-only.txt").read_text(encoding="utf-8").strip() == "extra"
        assert (repo / "README.md").read_text(encoding="utf-8").strip() == "initial"
        assert not (repo / "wt-only.txt").exists()
        status_proc = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert status_proc.stdout.strip() == ""

        # Assistant-home git auto-commit must never stage or commit worktrees/.
        home.memory_path.write_text("# MEMORY\n- worktree check\n", encoding="utf-8")
        commit_res = home.commit_turn(reason="test")
        assert commit_res["committed"] is True
        assert not any(f.startswith("worktrees/") or f == "worktrees" for f in commit_res["files"])

        # 2. Subdirectory preservation (committed subdir kept; untracked subdir falls back to worktree root).
        w_sub = hub.workers.spawn(
            "SUBDIR_TASK",
            cwd=repo / "sub",
            worktree=True,
            branch="feat/custom-sub",
            handback="never",
        )
        assert w_sub["worktree_branch"] == "feat/custom-sub"
        assert w_sub["cwd"] == str((Path(w_sub["worktree_path"]) / "sub").resolve())
        wait_until(lambda: hub.workers.get_worker(w_sub["id"])["status"] == "completed", timeout=10.0)

        w_untracked = hub.workers.spawn(
            "UNTRACKED_SUB",
            cwd=untracked_sub,
            worktree=True,
            branch="feat/untracked-fallback",
            handback="never",
        )
        assert w_untracked["cwd"] == w_untracked["worktree_path"]
        wait_until(lambda: hub.workers.get_worker(w_untracked["id"])["status"] == "completed", timeout=10.0)

        # 3. Handback prompt includes profile and worktree/branch metadata.
        w_hb = hub.workers.spawn(
            "HANDBACK_META",
            title="Meta worker",
            cwd=repo,
            profile="coder",
            worktree=True,
            branch="feat/wt-handback",
            handback="always",
        )
        wait_until(lambda: hub.workers.get_worker(w_hb["id"])["reported_at"] is not None, timeout=15.0)
        assert len(handback_payloads) == 1
        assert "profile: `coder`" in handback_payloads[0]
        assert f"worktree: `{w_hb['worktree_path']}` (branch `feat/wt-handback`)" in handback_payloads[0]

        # 4. Validation failures (fail-loud WorkerError and HTTP 400).
        with pytest.raises(workers_mod.WorkerError, match="--branch requires --worktree"):
            hub.workers.spawn("BAD", cwd=repo, worktree=False, branch="feat/orphan")
        st_no_wt, _ = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "BAD",
            "cwd": str(repo),
            "branch": "feat/orphan",
        })
        assert st_no_wt == 400

        with pytest.raises(workers_mod.WorkerError, match="git repository"):
            hub.workers.spawn("BAD", cwd=plain_dir, worktree=True)
        st_non_git, _ = _hub_req(base, hub.token, "/api/assistant/workers", {
            "prompt": "BAD",
            "cwd": str(plain_dir),
            "worktree": True,
        })
        assert st_non_git == 400

        for protected in ("main", "MASTER", "Main"):
            with pytest.raises(workers_mod.WorkerError, match="protected branch"):
                hub.workers.spawn("BAD", cwd=repo, worktree=True, branch=protected)

        with pytest.raises(workers_mod.WorkerError, match="Invalid git branch name"):
            hub.workers.spawn("BAD", cwd=repo, worktree=True, branch="bad..name")

        with pytest.raises(workers_mod.WorkerError, match="already exists"):
            hub.workers.spawn("BAD", cwd=repo, worktree=True, branch="feat/custom-sub")

        # 5. Rollback on SQLite insert failure cleans up both the worktree directory and branch.
        def _fail_connect():
            raise sqlite3.OperationalError("simulated insert failure")

        monkeypatch.setattr(hub.workers, "_connect", _fail_connect)
        with pytest.raises(sqlite3.OperationalError, match="simulated insert failure"):
            hub.workers.spawn("ROLLBACK", cwd=repo, worktree=True, branch="feat/rollback-check")
        monkeypatch.undo()

        ref_chk = subprocess.run(
            ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", "refs/heads/feat/rollback-check"],
            check=False,
        )
        assert ref_chk.returncode != 0
        wt_list = subprocess.run(
            ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "feat/rollback-check" not in wt_list
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_worker_cli_profile_and_worktree_forwarding_and_output(tmp_path, capsys):
    repo = _init_git_repo(tmp_path / "cli-repo")
    srv = FakeChat([{"content": "CLI_WORKER_OK"}] * 6)
    httpd, hub, _local, base = _start_hub_with_local(tmp_path, max_workers=2)
    hub.workers.handback_coalesce_s = 0.05
    try:
        hub.providers.add_profile(
            "cli-prof",
            protocol="openai-chat",
            api_base=srv.url,
            model="cli-prof-model",
            activate=True,
        )
        (assistant_home._resolve_home_path() / "hub.json").write_text(
            json.dumps({"url": base, "token": hub.token, "pid": 1}),
            encoding="utf-8",
        )

        # Human-readable spawn prints Profile and Worktree (branch ...).
        rc = cli.main([
            "worker", "spawn", "CLI_WT_TASK",
            "--title", "CLI WT",
            "--cwd", str(repo),
            "--profile", "cli-prof",
            "--worktree",
            "--branch", "feat/cli-wt",
            "--handback", "never",
        ])
        assert rc == 0
        spawn_out = capsys.readouterr().out
        assert "Profile: cli-prof" in spawn_out
        assert "Worktree: " in spawn_out and "(branch feat/cli-wt)" in spawn_out

        listed = hub.workers.list_workers(limit=10)["workers"]
        assert len(listed) == 1
        rec = listed[0]
        assert rec["profile"] == "cli-prof"
        assert rec["worktree_branch"] == "feat/cli-wt"
        assert rec["source_repo"] == str(repo.resolve())
        wait_until(lambda: hub.workers.get_worker(rec["id"])["status"] == "completed", timeout=10.0)

        # Human-readable status prints Profile and Worktree (branch ...).
        assert cli.main(["worker", "status", rec["id"]]) == 0
        status_out = capsys.readouterr().out
        assert "Profile: cli-prof" in status_out
        assert f"Worktree: {rec['worktree_path']} (branch feat/cli-wt)" in status_out

        # CLI forwards --branch without --worktree and surfaces server validation error cleanly.
        rc_no_wt = cli.main([
            "worker", "spawn", "BAD",
            "--cwd", str(repo),
            "--branch", "feat/no-wt",
        ])
        assert rc_no_wt == 1
        assert "--branch requires --worktree" in capsys.readouterr().err

        # CLI surfaces unknown profile error cleanly.
        rc_bad_prof = cli.main([
            "worker", "spawn", "BAD",
            "--cwd", str(repo),
            "--profile", "missing-prof",
        ])
        assert rc_bad_prof == 1
        assert "missing-prof" in capsys.readouterr().err
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.close()
