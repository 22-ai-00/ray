"""Side-channel human-like busy triage, deterministic status fast path, and localized acks."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from freehand.assistant import i18n
from freehand.assistant import providers as asst_providers
from freehand.runtime.agent import Agent

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_PEER_PREFIX_RE = re.compile(r"^\[Peer bot @mention \|[^\]]*\]\s*", re.IGNORECASE)
_VALID_ROUTES = frozenset({"steer", "quick_reply", "defer"})
_ROUTE_ALIASES = {"answer_now": "quick_reply"}
_BRIDGE_MARKER = "/api/bridge/v1"
_BRIDGE_TRIAGE_SEM = threading.Semaphore(2)
_CONFLICTING_EXTRA_KEYS = (
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "messages",
    "input",
    "system",
    "instructions",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "response_format",
    "text",
)

_TRAILING_PUNCT_RE = re.compile(r"[\s?？!！。.,，.~～…]+$")
_LEADING_GREETING_ZH_RE = re.compile(
    r"^(?:(?:喂|诶|哎|嗨|哈喽|你好|请问|那个|现在|目前|话说|顺便问下|问下)[，,\s]*)*(?:到底)?[，,\s]*"
)
_LEADING_GREETING_EN_RE = re.compile(r"^(?:hey|hi|hello|yo|uh|um|so|btw|quick question)[,:\s]+", re.IGNORECASE)

_DIRECTIVE_BLOCK_ZH_RE = re.compile(
    r"(顺便|另外|还有|帮我|请你|麻烦|记得|先别|不要|别忘|改成|换成|加上|去掉|删除|提交|推送|写个|"
    r"改一下|修改|查一下|看看这个|停止|取消|算了)"
)
_DIRECTIVE_BLOCK_EN_RE = re.compile(
    r"\b(also|please|don't|do not|stop|cancel|switch|change|use|add|remove|push|commit|fix|instead)\b",
    re.IGNORECASE,
)

_PURE_STATUS_ZH_RE = re.compile(
    r"^(?:"
    r"你在(?:干什么|干嘛|做什么|忙什么|搞什么|弄什么)(?:啊|呀|呢|啦)?"
    r"|(?:干嘛|干什么|忙什么|做什么|搞什么)(?:呢|啊|呀)?"
    r"|(?:你)?(?:这边|手头)?(?:进展|进度)(?:怎么样|如何|咋样)(?:了|啊|呢|呀)?"
    r"|(?:你)?有进展(?:吗|没|没有)(?:啊|呢)?"
    r"|(?:你)?(?:到|做到|跑到|干到|弄到|搞到)哪(?:一步)?(?:了|啊|呢|呀)?"
    r"|(?:你)?卡住(?:了|没)?(?:吗|没有|啊|呢)?"
    r"|(?:你)?还在(?:跑|执行|处理|弄|忙|干|做)(?:吗|着吗|啊|呢)?"
    r"|(?:你)?(?:好了|做完了|跑完了|弄完了|搞定了)(?:吗|没|没有|啊|呢)?"
    r"|还要多久(?:啊|呢|呀|才能好)?"
    r"|(?:现在|目前)?什么情况(?:了|啊|呢)?"
    r")$"
)
_PURE_STATUS_EN_RE = re.compile(
    r"^(?:"
    r"what(?:'s| is| are) you (?:doing|working on|up to)(?: right now| now)?"
    r"|how(?:'s| is) (?:it|that|the task) going"
    r"|any (?:progress|update|updates)(?: yet)?"
    r"|(?:status|progress)(?: update| check)?"
    r"|are you stuck"
    r"|(?:are you )?still (?:running|working|on it)"
    r"|(?:are you |is it )?(?:almost )?done(?: yet)?"
    r"|how much longer"
    r"|where are we(?: at)?"
    r"|what step are you on"
    r")$",
    re.IGNORECASE,
)

_MISSTEER_COMPLAINT_RE = re.compile(
    r"(?i)(加到任务|加进任务|塞进任务|塞到任务|塞任务里|放进任务|放到任务|补充进任务|写进任务|"
    r"给我加到|别加任务|别塞任务|别往任务|不是让你加|我只是问|我问你在干|"
    r"why did you add .{0,40}to (?:the )?task|"
    r"stop adding .{0,40}to (?:the )?task|"
    r"don'?t add .{0,40}to (?:the )?task|"
    r"i was just asking|i only asked)"
)
_BOT_COMPLAINT_RE = re.compile(
    r"(?i)(回一样|怎么一样|一模一样|复读机|太机械|模板话|听不懂人话|"
    r"same reply|same message|repeating yourself|robotic|canned response)"
)
_SOCIAL_ACK_ZH_RE = re.compile(
    r"^(?:谢谢|多谢|感谢|辛苦了|好的|好滴|好哒|行|行吧|嗯|嗯嗯|哦|哦哦|收到|明白|知道了|了解|"
    r"没事|没关系|不急|慢慢来|加油)(?:啊|呀|啦|哈|哦)?$"
)
_SOCIAL_ACK_EN_RE = re.compile(
    r"^(?:thanks|thank you|thx|ok|okay|got it|cool|nice|no rush|take your time|never mind|nvm)$",
    re.IGNORECASE,
)

_QUESTION_ZH_RE = re.compile(
    r"(吗|呢|嘛|啥|什么|怎么|咋|为什么|为啥|哪个|哪些|哪里|哪一步|谁|多久|多少|"
    r"是不是|能不能|可不可以|要不要|有没有|行不行|好不好|对不对|到底|干嘛|干啥)"
)
_QUESTION_EN_LEAD_RE = re.compile(
    r"^(?:what|why|how|when|where|who|which|is|are|was|were|do|does|did|can|could|will|would|should|have|has|any)\b",
    re.IGNORECASE,
)


def _strip_peer_prefix(text: str) -> str:
    return _PEER_PREFIX_RE.sub("", str(text or "").lstrip()).strip()


def _prefer_zh(text: str) -> bool:
    """Resolve Chinese vs English for incoming chat feedback without clobbering explicit RAY_LANG."""
    ray_lang = os.environ.get("RAY_LANG", "").strip().lower()
    if ray_lang.startswith("zh"):
        return True
    if ray_lang.startswith("en"):
        return False
    if _CJK_RE.search(text or ""):
        return True
    return i18n.is_zh()


def _clip_line(text: str, limit: int = 160) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _pick_non_repeating(candidates: list[str], previous_reply: str = "") -> str:
    prev = str(previous_reply or "").strip()
    for cand in candidates:
        if cand.strip() and cand.strip() != prev:
            return cand
    return candidates[0] if candidates else ""


def _log_triage_failure(
    kind: str,
    *,
    cfg: dict[str, Any] | None = None,
    detail: str = "",
    elapsed_ms: float = 0.0,
) -> None:
    """Emit a redacted diagnostic warning without ever logging credentials or user text."""
    provider = str((cfg or {}).get("provider") or "unknown")
    model = str((cfg or {}).get("model") or "unknown")
    safe_detail = asst_providers.redact_error_text(detail, limit=120) if detail else ""
    suffix = f": {safe_detail}" if safe_detail else ""
    logger.warning(
        "Busy triage %s (provider=%s model=%s elapsed_ms=%.0f)%s",
        kind,
        provider,
        model,
        max(0.0, float(elapsed_ms)),
        suffix,
    )


def default_steer_ack(
    incoming_text: str,
    *,
    previous_reply: str = "",
    active_turn_text: str = "",
) -> str:
    del active_turn_text
    snip = _clip_line(_strip_peer_prefix(incoming_text), 24)
    if _prefer_zh(incoming_text):
        if snip:
            candidates = [
                f"收到，我把「{snip}」一并带进当前任务处理。",
                f"明白，下一步会把「{snip}」顺手一起处理掉。",
                "好，这条补充记下了，当前任务往下推进时会一起落实。",
            ]
        else:
            candidates = [
                "收到，这条补充我记下了，当前任务下一步会一起处理。",
                "明白，这就带进手头任务里接着办。",
            ]
        return _pick_non_repeating(candidates, previous_reply)
    if snip:
        candidates = [
            f'Got it — I\'ll fold "{snip}" into the current task.',
            f'Noted — I\'ll include "{snip}" on the next step.',
            "Understood, working that into the running task now.",
        ]
    else:
        candidates = [
            "Got it — folded into the current task; I'll apply it on the next step.",
            "Understood — I'll carry that into the task as it moves forward.",
        ]
    return _pick_non_repeating(candidates, previous_reply)


def default_defer_ack(
    incoming_text: str,
    *,
    previous_reply: str = "",
    active_turn_text: str = "",
    is_question: bool = False,
) -> str:
    task_snip = _clip_line(asst_providers.redact_error_text(active_turn_text, limit=60), 28)
    if _prefer_zh(incoming_text):
        if is_question:
            candidates = [
                (
                    f"手头正在处理「{task_snip}」，这个问题我先记下来，当前任务收尾后马上认真答复你。"
                    if task_snip
                    else "手头还在忙当前任务，这个问题我先记下了，一收尾马上认真答复你。"
                ),
                "这个问题记下了，手头这项一结束立刻回复你。",
            ]
        else:
            candidates = [
                (
                    f"收到，我先把手头的「{task_snip}」收个尾，紧接着单独处理你这条（想马上切换可发 /stop）。"
                    if task_snip
                    else "收到，这条先记下来，当前任务收尾后立刻单独处理（想马上切换可发 /stop）。"
                ),
                "这条也记下了，等当前任务跑完按顺序单独处理。",
            ]
        return _pick_non_repeating(candidates, previous_reply)
    if is_question:
        candidates = [
            (
                f'I\'m wrapping up "{task_snip}" right now — I\'ve noted your question and '
                "will answer it as soon as this finishes."
                if task_snip
                else "I'm still on the current task — I've noted your question and will answer it right after."
            ),
            "Noted your question — I'll reply as soon as the current task wraps up.",
        ]
    else:
        candidates = [
            (
                f'Got it — I\'ll finish "{task_snip}" first, then handle this separately right after '
                "(send /stop to switch now)."
                if task_snip
                else "Got it — I'll handle this separately right after the current task finishes "
                "(send /stop to switch now)."
            ),
            "Noted that one too — I'll pick it up right after the current task ends.",
        ]
    return _pick_non_repeating(candidates, previous_reply)


def format_steered_note(incoming_text: str, *, limit: int = 160) -> str:
    clipped = _clip_line(incoming_text, limit)
    if _prefer_zh(incoming_text):
        return f"💬 已听取补充：{clipped}"
    return f"💬 Noted update: {clipped}"


def classify_meta_communication(text: str) -> str:
    """Detect complaints about mis-steering, robotic replies, or pure short courtesies."""
    clean = " ".join(_strip_peer_prefix(text).split())
    if not clean:
        return ""
    if _MISSTEER_COMPLAINT_RE.search(clean):
        return "missteer_complaint"
    if _BOT_COMPLAINT_RE.search(clean):
        return "bot_complaint"
    bare = _TRAILING_PUNCT_RE.sub("", clean).strip()
    if bare and len(bare) <= 24:
        if _SOCIAL_ACK_ZH_RE.match(bare) or _SOCIAL_ACK_EN_RE.match(bare):
            return "social_ack"
    return ""


def is_pure_status_query(text: str) -> bool:
    """High-precision detector for pure status/progress questions containing no new directive."""
    clean = " ".join(_strip_peer_prefix(text).split())
    if not clean or len(clean) > 48:
        return False
    if classify_meta_communication(clean):
        return False
    if _DIRECTIVE_BLOCK_ZH_RE.search(clean) or _DIRECTIVE_BLOCK_EN_RE.search(clean):
        return False
    bare = _TRAILING_PUNCT_RE.sub("", clean).strip()
    bare_zh = _LEADING_GREETING_ZH_RE.sub("", bare).strip()
    if bare_zh and _PURE_STATUS_ZH_RE.match(bare_zh):
        return True
    bare_en = _LEADING_GREETING_EN_RE.sub("", bare).strip()
    if bare_en and _PURE_STATUS_EN_RE.match(bare_en):
        return True
    return False


def is_question_like(text: str) -> bool:
    """Conservative question detector so uncertain questions never get folded into task steering."""
    clean = " ".join(_strip_peer_prefix(text).split())
    if not clean:
        return False
    if "?" in clean or "？" in clean:
        return True
    if _QUESTION_ZH_RE.search(clean):
        return True
    if _QUESTION_EN_LEAD_RE.search(clean):
        return True
    return False


def _format_duration_natural(elapsed_s: float, *, zh: bool) -> str:
    secs = max(0, int(round(float(elapsed_s or 0.0))))
    if secs < 2:
        return "刚启动" if zh else "just started"
    if secs < 60:
        return f"约 {secs} 秒" if zh else f"~{secs}s"
    mins, rem = divmod(secs, 60)
    if rem == 0:
        return f"约 {mins} 分钟" if zh else f"~{mins}m"
    return f"约 {mins} 分 {rem} 秒" if zh else f"~{mins}m {rem}s"


def _describe_live_progress(
    *,
    zh: bool,
    active_turn_text: str = "",
    active_doing: dict[str, Any] | None = None,
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    retrying: bool = False,
) -> tuple[str, str, str]:
    """Return `(task_snip, step_snip, dur_text)` safely redacted for human status replies."""
    task_snip = _clip_line(asst_providers.redact_error_text(active_turn_text, limit=120), 60)
    steps = [
        _clip_line(asst_providers.redact_error_text(str(s), limit=100), 64)
        for s in (active_recent_steps or [])
        if str(s or "").strip()
    ]
    doing_label = ""
    doing_text = ""
    doing_kind = ""
    if isinstance(active_doing, dict):
        doing_kind = str(active_doing.get("kind") or "").strip().lower()
        doing_label = _clip_line(asst_providers.redact_error_text(str(active_doing.get("label") or ""), limit=80), 60)
        doing_text = _clip_line(asst_providers.redact_error_text(str(active_doing.get("text") or ""), limit=80), 60)
    reason_snip = _clip_line(asst_providers.redact_error_text(active_reasoning, limit=100), 60)

    if retrying:
        step_snip = "重试模型连接" if zh else "retrying the model connection"
    elif doing_kind in ("command", "tool") and (doing_label or doing_text):
        step_snip = doing_label or doing_text
    elif doing_kind == "writing":
        step_snip = "整理回复内容" if zh else "writing the final reply"
    elif doing_kind == "compacting":
        step_snip = "整理上下文" if zh else "compacting context"
    elif steps:
        step_snip = steps[-1]
    elif doing_label:
        step_snip = doing_label
    elif reason_snip:
        step_snip = reason_snip
    elif active_tool_count > 0:
        step_snip = f"第 {active_tool_count} 步工具操作" if zh else f"tool step #{active_tool_count}"
    else:
        step_snip = ""

    dur_text = _format_duration_natural(elapsed_s, zh=zh)
    return task_snip, step_snip, dur_text


def synthesize_status_reply(
    incoming_text: str,
    *,
    active_turn_text: str = "",
    active_doing: dict[str, Any] | None = None,
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    retrying: bool = False,
    previous_reply: str = "",
) -> str:
    """Synthesize a concise, natural real-time status answer without touching the active task."""
    zh = _prefer_zh(incoming_text)
    task_snip, step_snip, dur_text = _describe_live_progress(
        zh=zh,
        active_turn_text=active_turn_text,
        active_doing=active_doing,
        active_tool_count=active_tool_count,
        active_recent_steps=active_recent_steps,
        active_reasoning=active_reasoning,
        elapsed_s=elapsed_s,
        retrying=retrying,
    )
    n_tools = max(0, int(active_tool_count or 0))
    if zh:
        tool_part = f"已执行 {n_tools} 步，" if n_tools > 0 else ""
        if retrying:
            task_part = f"「{task_snip}」" if task_snip else "当前任务"
            candidates = [
                f"正在跑{task_part}，刚卡在重试模型连接（{dur_text}），连上就继续推进。",
                f"还在处理{task_part}，目前在自动重试连接（{tool_part}{dur_text}），一恢复就会把结果发你。",
            ]
        elif task_snip and step_snip:
            candidates = [
                f"正在处理「{task_snip}」，眼下在「{step_snip}」（{tool_part}{dur_text}），做好就发你。",
                f"还在忙「{task_snip}」呢，刚推进到「{step_snip}」，{tool_part}跑了{dur_text}，完事立刻回传。",
                f"目前在做「{task_snip}」——当前步骤：「{step_snip}」（{dur_text}），有结果马上告诉你。",
            ]
        elif task_snip:
            candidates = [
                f"正在分析处理「{task_snip}」（{tool_part}{dur_text}），做好就发你。",
                f"还在推「{task_snip}」呢，目前刚{dur_text}，一有进展马上回你。",
            ]
        elif step_snip:
            candidates = [
                f"眼下正在「{step_snip}」（{tool_part}{dur_text}），跑完立刻告诉你。",
                f"正在推进中，当前步骤是「{step_snip}」（{dur_text}），好了一并回传。",
            ]
        else:
            candidates = [
                f"正在处理上一条任务（{tool_part}{dur_text}），还在分析中，好了一定第一时间发你。",
                f"刚在跟进你上一条请求（{dur_text}），还没停下，完成后马上告诉你。",
            ]
        return _pick_non_repeating(candidates, previous_reply)

    tool_part = f"{n_tools} tool step(s) so far, " if n_tools > 0 else ""
    if retrying:
        task_part = f'"{task_snip}"' if task_snip else "your task"
        candidates = [
            f"Working on {task_part} — currently retrying the model connection ({dur_text}). "
            "I'll continue as soon as it reconnects.",
            f"Still on {task_part}, hitting a temporary connection retry ({tool_part}{dur_text}). "
            "I'll report back right after it recovers.",
        ]
    elif task_snip and step_snip:
        candidates = [
            f'Working on "{task_snip}" — currently at "{step_snip}" ({tool_part}{dur_text}). '
            "I'll send the result once it's ready.",
            f'Still on "{task_snip}"; latest step is "{step_snip}" ({tool_part}{dur_text}). '
            "I'll update you as soon as it finishes.",
        ]
    elif task_snip:
        candidates = [
            f'Analyzing "{task_snip}" right now ({tool_part}{dur_text}). I\'ll share the result once done.',
            f'Still working through "{task_snip}" ({dur_text}). I\'ll reply right away when it wraps up.',
        ]
    elif step_snip:
        candidates = [
            f'Currently at "{step_snip}" ({tool_part}{dur_text}). I\'ll report back as soon as it\'s done.',
            f'Still in progress — latest step: "{step_snip}" ({dur_text}).',
        ]
    else:
        candidates = [
            f"Still working on your previous task ({tool_part}{dur_text}). I'll let you know as soon as it finishes.",
            f"Currently processing your previous request ({dur_text}) — I'll send the result once ready.",
        ]
    return _pick_non_repeating(candidates, previous_reply)


def synthesize_meta_reply(
    kind: str,
    incoming_text: str,
    *,
    active_turn_text: str = "",
    active_doing: dict[str, Any] | None = None,
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    retrying: bool = False,
    previous_reply: str = "",
) -> str:
    """Reply naturally to meta-communication/complaints/courtesies without polluting the task."""
    zh = _prefer_zh(incoming_text)
    if kind == "social_ack":
        candidates = (
            ["好嘞，有进展我马上叫你。", "嗯嗯，不客气，做好就发你。", "收到，我继续把当前任务收尾。"]
            if zh
            else [
                "No problem — I'll ping you once it's done.",
                "Sounds good, continuing on the current task now.",
                "Got it — I'll report back when it finishes.",
            ]
        )
        return _pick_non_repeating(candidates, previous_reply)

    status = synthesize_status_reply(
        incoming_text,
        active_turn_text=active_turn_text,
        active_doing=active_doing,
        active_tool_count=active_tool_count,
        active_recent_steps=active_recent_steps,
        active_reasoning=active_reasoning,
        elapsed_s=elapsed_s,
        retrying=retrying,
        previous_reply=previous_reply,
    )
    if kind == "bot_complaint":
        candidates = (
            [
                f"抱歉刚才回复太像模板了，这句没有加进任务里。{status}",
                f"不好意思刚才像复读机一样回你了，这条不会塞进任务。{status}",
            ]
            if zh
            else [
                f"Sorry for the repetitive reply — I didn't add this message to the task. {status}",
                f"My bad, that sounded canned. Leaving this out of the task. {status}",
            ]
        )
        return _pick_non_repeating(candidates, previous_reply)

    # missteer_complaint
    candidates = (
        [
            f"抱歉刚才误判了，你只是问进展，这条我不会加进任务里。{status}",
            f"不好意思刚刚理解岔了，没有把你这句塞进当前任务。{status}",
        ]
        if zh
        else [
            f"Sorry about that — I misread your question earlier, and I won't add this to the task. {status}",
            f"My bad, I shouldn't have folded that into the task. {status}",
        ]
    )
    return _pick_non_repeating(candidates, previous_reply)


def fallback_busy_decision(
    incoming_text: str,
    *,
    active_turn_text: str = "",
    active_doing: dict[str, Any] | None = None,
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    retrying: bool = False,
    previous_reply: str = "",
    is_peer_bot: bool = False,
) -> dict[str, str]:
    """Deterministic safe fallback when side-channel LLM triage fails, times out, or is unavailable."""
    if is_peer_bot:
        return {"route": "defer", "ack": "", "reply": ""}
    if is_pure_status_query(incoming_text):
        return {
            "route": "quick_reply",
            "ack": "",
            "reply": synthesize_status_reply(
                incoming_text,
                active_turn_text=active_turn_text,
                active_doing=active_doing,
                active_tool_count=active_tool_count,
                active_recent_steps=active_recent_steps,
                active_reasoning=active_reasoning,
                elapsed_s=elapsed_s,
                retrying=retrying,
                previous_reply=previous_reply,
            ),
        }
    meta = classify_meta_communication(incoming_text)
    if meta:
        return {
            "route": "quick_reply",
            "ack": "",
            "reply": synthesize_meta_reply(
                meta,
                incoming_text,
                active_turn_text=active_turn_text,
                active_doing=active_doing,
                active_tool_count=active_tool_count,
                active_recent_steps=active_recent_steps,
                active_reasoning=active_reasoning,
                elapsed_s=elapsed_s,
                retrying=retrying,
                previous_reply=previous_reply,
            ),
        }
    if is_question_like(incoming_text):
        return {
            "route": "defer",
            "ack": default_defer_ack(
                incoming_text,
                previous_reply=previous_reply,
                active_turn_text=active_turn_text,
                is_question=True,
            ),
            "reply": "",
        }
    return {
        "route": "steer",
        "ack": default_steer_ack(
            incoming_text,
            previous_reply=previous_reply,
            active_turn_text=active_turn_text,
        ),
        "reply": "",
    }


def _iter_json_objects(text: str) -> Iterator[dict[str, Any]]:
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        yield parsed
        return
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx >= 0:
        try:
            obj, end = decoder.raw_decode(text, idx)
        except ValueError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(obj, dict):
            yield obj
            idx = text.find("{", max(idx + 1, end))
        else:
            idx = text.find("{", idx + 1)


def _extract_reasoning_text(resp: Any) -> str:
    """Extract reasoning/thinking text across Chat, Anthropic, and Responses shapes as a fallback."""
    if not isinstance(resp, dict):
        return ""
    output = resp.get("output")
    parts: list[str] = []
    if isinstance(output, dict):
        for key in ("reasoning_content", "reasoning"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        details = output.get("reasoning_details")
        if isinstance(details, list):
            for entry in details:
                if isinstance(entry, dict):
                    for key in ("text", "summary"):
                        val = entry.get(key)
                        if isinstance(val, str) and val.strip():
                            parts.append(val)
    elif isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "thinking" and isinstance(item.get("thinking"), str):
                parts.append(item["thinking"])
            elif itype == "reasoning":
                for key in ("summary", "content"):
                    seq = item.get(key)
                    if isinstance(seq, list):
                        for sub in seq:
                            if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                                parts.append(sub["text"])
    return "\n".join(parts).strip()


def _parse_triage_json(raw: str) -> dict[str, str] | None:
    """Parse triage JSON tolerating <think> blocks, Markdown fences, and unrelated prose braces."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return None
    if _THINK_BLOCK_RE.search(cleaned):
        outside = _THINK_BLOCK_RE.sub(" ", cleaned).strip()
    elif "</think>" in cleaned.lower():
        idx = cleaned.lower().rfind("</think>")
        outside = cleaned[idx + len("</think>") :].strip()
    else:
        outside = cleaned

    candidates: list[str] = []
    if outside:
        for match in _FENCE_JSON_RE.finditer(outside):
            inner = match.group(1).strip()
            if inner:
                candidates.append(inner)
        candidates.append(outside)
    if outside != cleaned:
        for match in _FENCE_JSON_RE.finditer(cleaned):
            inner = match.group(1).strip()
            if inner and inner not in candidates:
                candidates.append(inner)
        candidates.append(cleaned)

    for cand in candidates:
        for obj in _iter_json_objects(cand):
            raw_route = str(obj.get("route") or "").strip().lower()
            route = _ROUTE_ALIASES.get(raw_route, raw_route)
            if route not in _VALID_ROUTES:
                continue
            ack = obj.get("ack").strip() if isinstance(obj.get("ack"), str) else ""
            reply = obj.get("reply").strip() if isinstance(obj.get("reply"), str) else ""
            if route == "quick_reply" and not reply:
                continue
            return {"route": route, "ack": ack, "reply": reply}
    return None


class _TriageAgent(Agent):
    """Side-channel Agent variant exposing zero tools (Agent.tools is a read-only property)."""

    @property
    def tools(self) -> list[dict[str, Any]]:
        return []


def _is_subscription_bridge(cfg: dict[str, Any]) -> bool:
    if str(cfg.get("auth") or "").strip() == "subscription_bridge":
        return True
    if str(cfg.get("profile_auth") or "").strip() == "subscription_bridge":
        return True
    extra = cfg.get("request_extra")
    if isinstance(extra, dict) and isinstance(extra.get("freehand_bridge"), dict):
        return True
    if _BRIDGE_MARKER in str(cfg.get("api_base") or ""):
        return True
    return False


def _build_triage_agent_cfg(base_cfg: dict[str, Any], workdir: str, *, timeout_s: float) -> dict[str, Any]:
    """Build an isolated low-effort single-shot config that never collides with Parked-MCP sessions."""
    cfg = dict(base_cfg)
    eff_timeout = max(1.0, float(timeout_s))
    cfg.update({
        "workdir": workdir,
        "reasoning_effort": "low",
        "max_turns": 1,
        "status_line": False,
        "progress_updates": False,
        "mid_turn_steering": "off",
        "stream_max_retries": 0,
        "request_max_retries": 0,
        "unbounded_connection_retries": False,
        "retry_budget_s": eff_timeout,
        "stream_idle_timeout_ms": max(1000, int(eff_timeout * 1000)),
    })
    provider = str(cfg.get("provider") or "")
    if provider == "copilot":
        cfg.pop("request_extra", None)
        cfg.pop("max_output_tokens", None)
        return cfg

    cfg["max_output_tokens"] = 2048
    raw_extra = cfg.get("request_extra")
    extra = dict(raw_extra) if isinstance(raw_extra, dict) else {}
    for bad_key in _CONFLICTING_EXTRA_KEYS:
        extra.pop(bad_key, None)

    if _is_subscription_bridge(cfg):
        existing_fb = extra.get("freehand_bridge")
        fb = dict(existing_fb) if isinstance(existing_fb, dict) else {}
        fb.pop("session_id", None)
        fb["engine"] = "replay"
        fb["effort"] = "low"
        fb["timeout_s"] = round(eff_timeout, 2)
        extra["freehand_bridge"] = fb
        extra["engine"] = "replay"
        extra["effort"] = "low"
    cfg["request_extra"] = extra or None
    return cfg


def _build_triage_prompts(
    incoming_text: str,
    *,
    active_turn_text: str = "",
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    recalled_context: str = "",
    active_doing: dict[str, Any] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    recent_side_exchanges: list[dict[str, str]] | None = None,
) -> tuple[str, str]:
    zh = _prefer_zh(incoming_text)
    steps = [
        _clip_line(asst_providers.redact_error_text(str(s), limit=120), 100)
        for s in (active_recent_steps or [])[-5:]
        if str(s or "").strip()
    ]
    task_clip = _clip_line(asst_providers.redact_error_text(active_turn_text, limit=400), 400)
    reason_clip = _clip_line(asst_providers.redact_error_text(active_reasoning, limit=300), 260)
    recall_clip = str(recalled_context or "").strip()[:800]
    incoming_clip = str(incoming_text or "").strip()[:1200]
    dur_text = _format_duration_natural(elapsed_s, zh=zh)

    doing_str = ""
    if isinstance(active_doing, dict):
        d_kind = str(active_doing.get("kind") or "").strip()
        d_label = _clip_line(asst_providers.redact_error_text(str(active_doing.get("label") or ""), limit=100), 80)
        d_text = _clip_line(asst_providers.redact_error_text(str(active_doing.get("text") or ""), limit=100), 80)
        parts = [p for p in (d_kind, d_label or d_text) if p]
        doing_str = ": ".join(parts)

    side_lines: list[str] = []
    for ex in (recent_side_exchanges or [])[-4:]:
        if not isinstance(ex, dict):
            continue
        u = _clip_line(asst_providers.redact_error_text(str(ex.get("user") or ""), limit=140), 120)
        r = _clip_line(asst_providers.redact_error_text(str(ex.get("reply") or ""), limit=180), 160)
        rt = str(ex.get("route") or "quick_reply").strip()
        if u or r:
            side_lines.append(f"User: {u} -> Ray ({rt}): {r}")

    if zh:
        sys_prompt = (
            "你是 Ray 的并行听觉分诊器。Ray 当前正在执行后台任务，此时对方发来了新消息。\n"
            "你没有任何工具可用，只输出一个严格的 JSON 对象，不要附加解释文字：\n"
            '{"route": "steer"|"quick_reply"|"defer", "ack": "简短自然的确认", "reply": "仅 quick_reply 填写"}\n\n'
            "分诊规则（必须像真人助理一样自然，严禁机械模板腔）：\n"
            '- "quick_reply"：以下情况必选 quick_reply，绝不塞进当前任务：\n'
            "  1) 进度/状态追问（你在干什么、干嘛呢、进展怎么样、到哪一步了、卡住了吗、还要多久等）"
            "——结合下面真实运行进展用自然口语直接回复；\n"
            "  2) 情绪吐槽、元沟通、纠正互动方式（如“我问你在干什么你加进任务干啥”“别塞任务里”）、"
            "闲聊、致谢或无需跑工具就能答复的轻量提问——直接自然回应，切忌重复上一句措辞；\n"
            "  填在 reply 中，ack 留空。\n"
            '- "steer"：只有明确针对当前正在执行任务的补充需求、纠偏、约束或追加要求'
            "（如“顺便把英文版也改了”“先别推送”“换用 B 接口”）才选 steer。"
            "在 ack 里写 1 句简短、贴合语境的真人确认（不要用“已补充进当前任务（正在执行中…）”这种套话）。\n"
            '- "defer"：明确与当前任务独立、且确实需要执行工具、读文件、写代码或联网调研的新任务。'
            "在 ack 里自然说明手头正在忙什么、做完接着处理。\n"
            "绝对不要因为拿不准就把提问、吐槽或元沟通误判为 steer；拿不准时宁可 quick_reply 或 defer。"
        )
        lines = [
            f"当前任务：{task_clip or '（正在执行中）'}",
            f"已运行时长：{dur_text} | 已执行工具次数：{max(0, int(active_tool_count))}",
        ]
        if doing_str:
            lines.append(f"当前阶段：{doing_str}")
        if reason_clip:
            lines.append(f"最新进展/思考摘要：{reason_clip}")
        if steps:
            lines.append("最近步骤：" + " | ".join(steps))
        if side_lines:
            lines.append("近期忙时对话（注意衔接上下文，避免重复措辞）：\n" + "\n".join(side_lines))
        if recall_clip:
            lines.append(f"相关记忆（只读参考）：\n{recall_clip}")
        lines.append(f"刚发来的新消息：\n{incoming_clip}")
        return sys_prompt, "\n".join(lines)

    sys_prompt = (
        "You are Ray's concurrent listening triage classifier. Ray is busy executing an active task and "
        "a new message just arrived.\n"
        "You have NO tools. Reply with ONLY one strict JSON object and no extra prose:\n"
        '{"route": "steer"|"quick_reply"|"defer", "ack": "brief natural ack", "reply": "only for quick_reply"}\n\n'
        "Routing rules (sound like a natural human assistant, never robotic templates):\n"
        '- "quick_reply": ALWAYS choose quick_reply (never steer into the task) for:\n'
        "  1) Status/progress inquiries ('what are you doing?', 'any progress?', 'what step?', 'stuck?', "
        "'how much longer?') — answer naturally using the live progress below;\n"
        "  2) Meta-communication, complaints about interaction style ('why did you add that to the task?', "
        "'stop putting this in the task'), thanks, casual chat, or lightweight questions answerable without "
        "tools — respond directly and naturally without repeating your previous wording;\n"
        "  Put the answer in `reply` and leave `ack` empty.\n"
        '- "steer": ONLY choose steer for explicit supplements, constraints, or corrections to the SAME '
        "active task (e.g., 'also update the English version', 'hold off on pushing', 'use endpoint B'). "
        "Write one brief, context-aware human confirmation in `ack` (avoid robotic boilerplate).\n"
        '- "defer": genuinely separate new tasks that require tools, files, code edits, or web research. '
        "Briefly say what you're finishing first and that you'll pick this up right after.\n"
        "Never default ambiguous questions, complaints, or meta-comments to steer; prefer quick_reply or defer."
    )
    lines = [
        f"Active task: {task_clip or '(in progress)'}",
        f"Elapsed: {dur_text} | Tools run so far: {max(0, int(active_tool_count))}",
    ]
    if doing_str:
        lines.append(f"Current phase: {doing_str}")
    if reason_clip:
        lines.append(f"Latest progress/thought summary: {reason_clip}")
    if steps:
        lines.append("Recent steps: " + " | ".join(steps))
    if side_lines:
        lines.append("Recent busy side-exchanges (stay coherent and vary phrasing):\n" + "\n".join(side_lines))
    if recall_clip:
        lines.append(f"Recalled context (read-only):\n{recall_clip}")
    lines.append(f"New incoming message:\n{incoming_clip}")
    return sys_prompt, "\n".join(lines)


def _extract_base_cfg(controller: Any) -> dict[str, Any] | None:
    agent = getattr(controller, "agent", None)
    cfg = getattr(agent, "cfg", None)
    if isinstance(cfg, dict) and cfg:
        return dict(cfg)
    cdir = getattr(controller, "dir", None)
    if cdir is not None:
        cfg_path = Path(cdir) / "config.json"
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded:
                    return loaded
            except (OSError, ValueError):
                return None
    return None


def classify_and_maybe_reply(
    controller: Any,
    incoming_text: str,
    *,
    active_turn_text: str = "",
    active_tool_count: int = 0,
    active_recent_steps: list[str] | None = None,
    recalled_context: str = "",
    active_doing: dict[str, Any] | None = None,
    active_reasoning: str = "",
    elapsed_s: float = 0.0,
    recent_side_exchanges: list[dict[str, str]] | None = None,
    retrying: bool = False,
    is_peer_bot: bool = False,
    timeout_s: float | None = None,
    runner: Callable[[str], str] | None = None,
) -> dict[str, str] | None:
    """Classify a busy-turn inbound message into steer, quick_reply, or defer within timeout_s."""
    # Pure human status questions return live progress instantaneously with zero LLM latency or failure risk.
    if runner is None and not is_peer_bot and is_pure_status_query(incoming_text):
        prev_reply = ""
        if recent_side_exchanges:
            prev_reply = str((recent_side_exchanges[-1] or {}).get("reply") or "")
        return {
            "route": "quick_reply",
            "ack": "",
            "reply": synthesize_status_reply(
                incoming_text,
                active_turn_text=active_turn_text,
                active_doing=active_doing,
                active_tool_count=active_tool_count,
                active_recent_steps=active_recent_steps,
                active_reasoning=active_reasoning,
                elapsed_s=elapsed_s,
                retrying=retrying,
                previous_reply=prev_reply,
            ),
        }

    sys_prompt, user_prompt = _build_triage_prompts(
        incoming_text,
        active_turn_text=active_turn_text,
        active_tool_count=active_tool_count,
        active_recent_steps=active_recent_steps,
        recalled_context=recalled_context,
        active_doing=active_doing,
        active_reasoning=active_reasoning,
        elapsed_s=elapsed_s,
        recent_side_exchanges=recent_side_exchanges,
    )
    base_cfg: dict[str, Any] | None = None
    if runner is None:
        base_cfg = _extract_base_cfg(controller)
        if not base_cfg:
            _log_triage_failure("missing_config")
            return None

    is_bridge = bool(base_cfg is not None and _is_subscription_bridge(base_cfg))
    eff_timeout_s = float(timeout_s) if timeout_s is not None else (15.0 if is_bridge else 12.0)

    acquired_bridge = False
    if runner is None and is_bridge:
        if not _BRIDGE_TRIAGE_SEM.acquire(blocking=False):
            _log_triage_failure("bridge_busy", cfg=base_cfg)
            return None
        acquired_bridge = True

    done = threading.Event()
    timed_out = threading.Event()
    result_box: list[str | None] = [None]
    reasoning_box: list[str] = [""]
    err_box: list[str] = [""]
    agent_holder: list[Any] = [None]
    t0 = time.monotonic()

    def _run() -> None:
        agent: Any = None
        try:
            if runner is not None:
                result_box[0] = str(runner(user_prompt) or "")
                return
            assert base_cfg is not None
            with tempfile.TemporaryDirectory(prefix="ray-triage-") as td:
                h = Path(td) / "triage"
                h.mkdir()
                triage_cfg = _build_triage_agent_cfg(base_cfg, td, timeout_s=eff_timeout_s)
                (h / "config.json").write_text(json.dumps(triage_cfg), encoding="utf-8")
                (h / "prompt.md").write_text(sys_prompt, encoding="utf-8", newline="\n")
                agent = _TriageAgent(h)
                agent.log_to_stderr = False
                agent_holder[0] = agent
                if timed_out.is_set():
                    return
                agent.start()
                if timed_out.is_set():
                    return
                agent.items = [agent.provider.user([{"type": "input_text", "text": user_prompt}])]
                resp = agent.call_model()
                _, calls, reply = agent.provider.digest(resp, False)
                reasoning_box[0] = _extract_reasoning_text(resp)
                result_box[0] = "" if (calls and not (reply or "").strip()) else str(reply or "")
        except Exception as exc:  # noqa: BLE001
            err_box[0] = f"{type(exc).__name__}: {exc}"
            result_box[0] = None
        finally:
            if agent is not None:
                close_fn = getattr(getattr(agent, "provider", None), "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            if acquired_bridge:
                _BRIDGE_TRIAGE_SEM.release()
            done.set()

    worker = threading.Thread(target=_run, name="ray-triage-call", daemon=True)
    worker.start()
    if not done.wait(timeout=max(0.05, eff_timeout_s)):
        timed_out.set()
        agent = agent_holder[0]
        if agent is not None:
            with contextlib.suppress(Exception):
                agent.cancel()
        _log_triage_failure("timeout", cfg=base_cfg, elapsed_ms=(time.monotonic() - t0) * 1000.0)
        return None
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if result_box[0] is None:
        _log_triage_failure("provider_error", cfg=base_cfg, detail=err_box[0], elapsed_ms=elapsed_ms)
        return None
    parsed = _parse_triage_json(result_box[0])
    if parsed is None and reasoning_box[0]:
        parsed = _parse_triage_json(reasoning_box[0])
    if parsed is None:
        kind = "empty_reply" if not (result_box[0].strip() or reasoning_box[0].strip()) else "parse_failed"
        _log_triage_failure(kind, cfg=base_cfg, elapsed_ms=elapsed_ms)
        return None
    return parsed
