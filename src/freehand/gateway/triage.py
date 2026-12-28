"""Side-channel human-like busy triage, deterministic status fast path, and localized acks."""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from freehand.assistant import home as assistant_home
from freehand.assistant import i18n
from freehand.assistant import providers as asst_providers
from freehand.runtime.agent import Agent

logger = logging.getLogger(__name__)

DEFAULT_TRIAGE_TIMEOUT_S = 12.0
MIN_TRIAGE_TIMEOUT_S = 3.0
MAX_TRIAGE_TIMEOUT_S = 45.0
DEFAULT_PROACTIVE_CHECKIN_S = 180.0
MIN_PROACTIVE_CHECKIN_S = 15.0
MAX_PROACTIVE_CHECKIN_S = 1800.0
DEFAULT_PROACTIVE_CHECKIN_TIMEOUT_S = 8.0
_PROACTIVE_CHECKIN_MIN_CHARS = 4
_PROACTIVE_CHECKIN_MAX_CHARS = 160

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_PEER_PREFIX_RE = re.compile(r"^\[Peer bot @mention \|[^\]]*\]\s*", re.IGNORECASE)
_YAML_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|$)", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNCLOSED_HTML_COMMENT_RE = re.compile(r"<!--.*\Z", re.DOTALL)
_FENCE_BLOCK_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"(?:```|~~~).*\Z", re.DOTALL)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}(?:\s+|$)")
_MD_HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
_MD_QUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s?)+")
_PERSONA_MAX_READ_BYTES = 65536

VALID_ROUTES = frozenset({"steer", "quick_reply", "defer", "steer_worker", "spawn_worker", "interrupt"})
_VALID_ROUTES = VALID_ROUTES
_ROUTE_ALIASES = {"answer_now": "quick_reply"}
_PEER_BOT_BLOCKED_ROUTES = frozenset({"interrupt", "steer_worker", "spawn_worker"})
_TERMINAL_WORKER_STATUSES = frozenset({"completed", "failed", "canceled", "interrupted"})
_TRIAGE_OFF_TOKENS = frozenset({"off", "disable", "disabled", "none", "false"})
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

_INTERRUPT_BLOCKER_ZH_RE = re.compile(
    r"(检查|排查|查看|看看|修一下|修复|修改|实现|加上|增加|添加|写一个|写个|按钮|服务|进程|容器|"
    r"脚本|接口|功能|日志|报错|原因|为什么|为啥|怎么回事|推送|提交|部署|测试)"
)
_INTERRUPT_BLOCKER_EN_RE = re.compile(
    r"\b(check|fix|debug|investigate|inspect|add|implement|create|build|write|why|how|"
    r"button|service|server|daemon|container|process|script|endpoint|feature|log|logs|"
    r"error|crash|bug|push|commit|deploy|merge|meeting|docker|nginx|tests?)\b",
    re.IGNORECASE,
)
_INTERRUPT_LEAD_ZH_RE = re.compile(
    r"^(?:(?:喂|诶|哎|嗨|ray|文鳐|等等|等一下|慢着|麻烦|请|你|能|可以|能不能|请你)[，,\s]*)+",
    re.IGNORECASE,
)
_INTERRUPT_LEAD_EN_RE = re.compile(
    r"^(?:(?:hey|hi|yo|ray|wait|hold on|hang on|excuse me|please|can you|could you|would you)[,:\s]+)+",
    re.IGNORECASE,
)
_INTERRUPT_WAIT_LEAD_EN_RE = re.compile(r"^(?:(?:hey|hi|yo|ray)[,:\s]+)*(?:wait|hold on|hang on)\b", re.IGNORECASE)
_INTERRUPT_ZH_RE = re.compile(
    r"^(?:算了[，,\s]*)?(?:先)?(?:停一下|停下|暂停(?:一下)?|别跑了|别做了|别继续了|停掉|打住|先别管这个了)"
    r"(?:吧|啦|啊)?(?:[，,\s]*(?:听我说|我有个事|换个方向|先聊这个|说点别的))?(?:吗)?$"
)
_INTERRUPT_EN_RE = re.compile(
    r"^(?:never\s*mind[,:\s]+)?(?:please\s+)?"
    r"(?:stop(?:\s+(?:that|it|this|everything|now|right\s+now|running|for\s+a\s+(?:sec|second|moment)))?"
    r"|pause(?:\s+(?:that|it|this|for\s+a\s+(?:sec|second|moment)))?"
    r"|cancel\s+(?:that|it|this)"
    r"|abort(?:\s+(?:that|it|this))?)"
    r"(?:\s*(?:,|and)?\s*(?:please|listen(?:\s+to\s+me)?|hear\s+me\s+out|for\s+a\s+(?:sec|second|moment)))?$",
    re.IGNORECASE,
)
_INTERRUPT_WAIT_LISTEN_EN_RE = re.compile(r"^(?:listen\s+to\s+me|hear\s+me\s+out)$", re.IGNORECASE)


def _resolve_home_root(home_root: Path | str | Any | None = None) -> Path:
    """Resolve assistant home read-only without creating directories or files."""
    if home_root is None:
        return assistant_home._resolve_home_path()
    if isinstance(home_root, (str, Path, os.PathLike)):
        return Path(os.fspath(home_root)).expanduser()
    root = getattr(home_root, "root", None)
    if root is not None:
        return Path(root).expanduser()
    return assistant_home._resolve_home_path()


def _parse_clean_str(raw: Any, default: str = "") -> str:
    if not isinstance(raw, str):
        return default
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        return default
    return raw.strip()


def _parse_timeout_s(raw: Any, default: float = DEFAULT_TRIAGE_TIMEOUT_S) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default
        raw = text
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or val < MIN_TRIAGE_TIMEOUT_S or val > MAX_TRIAGE_TIMEOUT_S:
        return default
    return val


def _parse_proactive_checkin_s(raw: Any, default: float = DEFAULT_PROACTIVE_CHECKIN_S) -> float:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default
        if text.lower() in _TRIAGE_OFF_TOKENS:
            return 0.0
        raw = text
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    if val == 0.0:
        return 0.0
    if MIN_PROACTIVE_CHECKIN_S <= val <= MAX_PROACTIVE_CHECKIN_S:
        return val
    return default


def _normalize_triage_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "profile": _parse_clean_str(src.get("profile"), ""),
        "model": _parse_clean_str(src.get("model"), ""),
        "timeout_s": _parse_timeout_s(src.get("timeout_s"), DEFAULT_TRIAGE_TIMEOUT_S),
        "proactive_checkin_s": _parse_proactive_checkin_s(
            src.get("proactive_checkin_s"),
            DEFAULT_PROACTIVE_CHECKIN_S,
        ),
    }


def load_triage_config(home_root: Path | None = None) -> dict[str, Any]:
    """Read-only loader for `assistant.json['triage']` with validated env var overrides."""
    root = _resolve_home_root(home_root)
    data = assistant_home._read_json(root / "assistant.json")
    raw_triage = data.get("triage") if isinstance(data, dict) else None
    cfg = _normalize_triage_config(raw_triage if isinstance(raw_triage, dict) else None)

    env_profile = os.environ.get("FREEHAND_TRIAGE_PROFILE")
    if env_profile is not None and env_profile.strip():
        cfg["profile"] = _parse_clean_str(env_profile, cfg["profile"])

    env_model = os.environ.get("FREEHAND_TRIAGE_MODEL")
    if env_model is not None and env_model.strip():
        cfg["model"] = _parse_clean_str(env_model, cfg["model"])

    env_timeout = os.environ.get("FREEHAND_TRIAGE_TIMEOUT_S")
    if env_timeout is not None and env_timeout.strip():
        cfg["timeout_s"] = _parse_timeout_s(env_timeout, cfg["timeout_s"])

    env_checkin = os.environ.get("FREEHAND_PROACTIVE_CHECKIN_S")
    if env_checkin is not None and env_checkin.strip():
        cfg["proactive_checkin_s"] = _parse_proactive_checkin_s(env_checkin, cfg["proactive_checkin_s"])

    return cfg


def load_persona_cue(home_root: Path | None = None, max_chars: int = 400) -> str:
    """Safely extract the opening persona paragraph from `SELF.md`, redacted and bounded."""
    if isinstance(max_chars, bool) or max_chars <= 0:
        return ""
    try:
        path = _resolve_home_root(home_root) / "SELF.md"
        if not path.is_file():
            return ""
        with path.open("rb") as fh:
            raw_bytes = fh.read(_PERSONA_MAX_READ_BYTES)
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""

    text = _YAML_FRONTMATTER_RE.sub("", text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _UNCLOSED_HTML_COMMENT_RE.sub(" ", text)
    text = _FENCE_BLOCK_RE.sub("\n\n", text)
    text = _UNCLOSED_FENCE_RE.sub("\n\n", text)

    para_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if para_lines:
                break
            continue
        if _MD_HEADING_RE.match(stripped) or _MD_HR_RE.match(stripped):
            if para_lines:
                break
            continue
        cleaned = _MD_QUOTE_PREFIX_RE.sub("", stripped).strip()
        if not cleaned:
            if para_lines:
                break
            continue
        para_lines.append(cleaned)

    if not para_lines:
        return ""
    joined = " ".join(" ".join(para_lines).split())
    if not joined:
        return ""
    redacted = asst_providers.redact_error_text(joined, limit=max_chars)
    return redacted[:max_chars]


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
    if limit <= 0:
        return ""
    if len(clean) <= limit:
        return clean
    if limit == 1:
        return clean[:1]
    return clean[: limit - 1].rstrip() + "…"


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


def default_interrupt_ack(
    incoming_text: str,
    *,
    previous_reply: str = "",
    active_turn_text: str = "",
) -> str:
    task_snip = _clip_line(asst_providers.redact_error_text(active_turn_text, limit=60), 24)
    if _prefer_zh(incoming_text):
        if task_snip:
            candidates = [
                f"好，我先把「{task_snip}」停下来，你说。",
                f"收到，先暂停「{task_snip}」，我听着呢。",
                "好嘞，手头先停下，你说你想改什么。",
            ]
        else:
            candidates = [
                "好，先停下来，你说。",
                "收到，先暂停了，我听着呢。",
                "行，手头先停住，你说吧。",
            ]
        return _pick_non_repeating(candidates, previous_reply)
    if task_snip:
        candidates = [
            f'Sure, pausing "{task_snip}" now — go ahead.',
            f'Got it, stopping "{task_snip}" so we can talk.',
            "Okay, holding off on that for now — what's up?",
        ]
    else:
        candidates = [
            "Sure, stopping here — go ahead.",
            "Got it, paused now — I'm listening.",
            "Okay, holding off — what would you like to switch to?",
        ]
    return _pick_non_repeating(candidates, previous_reply)


def default_steer_worker_ack(
    incoming_text: str,
    *,
    worker_title: str = "",
    worker_id: str = "",
    previous_reply: str = "",
) -> str:
    label = _clip_line(asst_providers.redact_error_text(worker_title or worker_id, limit=60), 28)
    if _prefer_zh(incoming_text):
        if label:
            candidates = [
                f"好，我把这条补充转给后台的「{label}」了。",
                f"收到，已经顺手同步给后台任务「{label}」。",
                f"明白，这就让「{label}」把你的要求带进去。",
            ]
        else:
            candidates = [
                "好，这条补充已经转给对应的后台任务了。",
                "收到，已同步给后台在跑的任务。",
            ]
        return _pick_non_repeating(candidates, previous_reply)
    if label:
        candidates = [
            f'Got it — passed that update to background worker "{label}".',
            f'Noted — forwarded your tweak to "{label}".',
            f'Sure, I\'ve synced that into "{label}" now.',
        ]
    else:
        candidates = [
            "Got it — passed that update to the background worker.",
            "Noted — forwarded your instructions to the running worker.",
        ]
    return _pick_non_repeating(candidates, previous_reply)


def default_spawn_worker_ack(
    incoming_text: str,
    *,
    worker_title: str = "",
    previous_reply: str = "",
) -> str:
    label = _clip_line(asst_providers.redact_error_text(worker_title, limit=60), 28)
    if _prefer_zh(incoming_text):
        if label:
            candidates = [
                f"好，这个单独开个后台任务「{label}」并行跑，不耽误我手头这件。",
                f"收到，已经把「{label}」丢到后台并行处理了，做完喊你。",
                f"明白，另起了一个后台任务「{label}」，有结果马上告诉你。",
            ]
        else:
            candidates = [
                "好，这个单独开个后台任务并行跑，不打断我手头的工作。",
                "收到，已经丢后台并行处理了，跑完就通知你。",
            ]
        return _pick_non_repeating(candidates, previous_reply)
    if label:
        candidates = [
            f'Got it — spun up a separate background worker for "{label}" so my current task keeps moving.',
            f'On it — started "{label}" in the background and I\'ll report back once it finishes.',
            f'Sure, kicked off "{label}" in parallel without interrupting this turn.',
        ]
    else:
        candidates = [
            "Got it — spun that off into a separate background worker so I can keep going here.",
            "On it — running that in the background now; I'll update you when it finishes.",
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


def is_natural_interrupt_request(text: str) -> bool:
    """High-precision detector for explicit requests to pause/stop the active turn and listen."""
    clean = " ".join(_strip_peer_prefix(text).split())
    if not clean or len(clean) > 64:
        return False
    if is_pure_status_query(clean) or classify_meta_communication(clean):
        return False
    if _INTERRUPT_BLOCKER_ZH_RE.search(clean) or _INTERRUPT_BLOCKER_EN_RE.search(clean):
        return False
    bare = _TRAILING_PUNCT_RE.sub("", clean).strip()
    if not bare:
        return False

    zh_body = _INTERRUPT_LEAD_ZH_RE.sub("", bare).strip()
    if zh_body and _INTERRUPT_ZH_RE.match(zh_body):
        return True

    has_wait_lead = bool(_INTERRUPT_WAIT_LEAD_EN_RE.match(bare))
    en_body = _INTERRUPT_LEAD_EN_RE.sub("", bare).strip()
    if en_body and _INTERRUPT_EN_RE.match(en_body):
        return True
    if has_wait_lead and en_body and _INTERRUPT_WAIT_LISTEN_EN_RE.match(en_body):
        return True
    return False


_UNCLOSED_THINK_RE = re.compile(r"<think\b.*\Z", re.DOTALL | re.IGNORECASE)
_CHECKIN_OUTER_QUOTES = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("「", "」"),
    ("『", "』"),
    ("`", "`"),
)
_QUOTED_SPAN_RE = re.compile(r'「([^「」]+)」|『([^『』]+)』|“([^“”]+)”|"([^"]+)"')
_CHECKIN_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"跟你说一声"
    r"|还在推进\s*[（(]\s*约"
    r"|还在跑\s*[（(]\s*约"
    r"|还在整理分析中\s*[（(]\s*约"
    r"|已(?:做|跑|执行)\s*\d+\s*步"
    r"|这一步已(?:跑|运行|执行)"
    r"|约\s*\d+\s*(?:分(?:\s*\d+\s*秒)?|分钟|秒)"
    r"|quick\s+heads-?up"
    r"|\b\d+\s*step(?:\(s\)|s)?\s+in\b"
    r"|this\s+step\s+has\s+taken\s+~?\d+"
    r")",
    re.IGNORECASE,
)
_RAW_INTERNAL_TOOL_RE = re.compile(r"\b(?:apply_patch|view_image|request_user_input)\b", re.IGNORECASE)
_RAW_CLI_FLAG_RE = re.compile(r"(?:^|\s)--?[A-Za-z][A-Za-z0-9_-]*(?:\s|$)")
_TRUNCATED_ASCII_RE = re.compile(r"[A-Za-z0-9_./-]\s*(?:\.\.\.|…)")
_THREE_EN_WORDS_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]*(?:\s+[A-Za-z][A-Za-z0-9_.-]*){2,}\b")
_EN_CMD_VERB_ARG_RE = re.compile(
    r"\b(?:check|install|run|set|setup|configure|build|deploy|verify|inspect|sync|"
    r"upload|download|fetch|clone|pull|push|test|read|write|edit|update|create|delete|"
    r"remove|list|search|find|open|start|stop|restart|fix|debug|git|pytest|pip|uv|"
    r"npm|curl|docker|bash|sh|ssh|scp|rsync|ls|cat|grep|rg|sed|awk)"
    r"\s+[A-Za-z0-9_./-]+",
    re.IGNORECASE,
)
_ASCII_TWO_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*\s+[A-Za-z][A-Za-z0-9_.-]*")
_JSON_BRACE_RE = re.compile(r"\{[^{}]{0,200}\}")


def _resolve_checkin_zh(active_turn_text: str, lang: str = "") -> bool:
    norm_lang = i18n._normalize_override(lang) if lang else None
    if norm_lang in i18n.SUPPORTED_LANGUAGES:
        return norm_lang == "zh"
    return _prefer_zh(active_turn_text)


def build_proactive_checkin_message(
    active_turn_text: str,
    *,
    elapsed_s: float = 0.0,
    step_elapsed_s: float = 0.0,
    tool_name: str = "",
    doing: str = "",
    retrying: bool = False,
    tool_count: int = 0,
    lang: str = "",
    checkin_index: int = 1,
) -> str:
    """Build one concise, natural fallback check-in without echoing prompts, tools, or exact timers."""
    del tool_name, doing, tool_count
    zh = _resolve_checkin_zh(active_turn_text, lang=lang)
    is_second_or_stalled = (
        int(checkin_index or 1) >= 2
        or float(step_elapsed_s or 0.0) >= 180.0
        or float(elapsed_s or 0.0) >= 600.0
    )

    if zh:
        if retrying:
            return "接口刚抖了一下，正在重试，稍等一会儿，弄好马上发你。"
        if is_second_or_stalled:
            return "这一步比预期慢了点，还在盯着跑，有进展第一时间跟你说。"
        return "这边还在继续处理，稍微花点时间，弄完马上发你。"

    if retrying:
        return "Hit a quick connection hiccup — retrying now, I'll send it over as soon as it's ready."
    if is_second_or_stalled:
        return (
            "This part is taking a bit longer than usual — "
            "still watching it run and I'll update you as soon as there's progress."
        )
    return "Still working on it — taking a little while, I'll send it over as soon as it's done."


def _strip_checkin_wrappers(raw: str) -> str:
    text = str(raw or "")
    text = _THINK_BLOCK_RE.sub(" ", text)
    if "</think>" in text.lower():
        idx = text.lower().rfind("</think>")
        text = text[idx + len("</think>") :]
    text = _UNCLOSED_THINK_RE.sub(" ", text)
    text = _FENCE_BLOCK_RE.sub(
        lambda m: re.sub(r"^(?:```|~~~)[^\n]*\n?|\n?(?:```|~~~)\s*$", "", m.group(0)),
        text,
    )
    text = " ".join(text.split())
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for left, right in _CHECKIN_OUTER_QUOTES:
            if text.startswith(left) and text.endswith(right):
                text = text[len(left) : len(text) - len(right)].strip()
                changed = True
                break
    return text


_CHECKIN_SKIP_RE = re.compile(
    r'^[\[(\'"“‘「『`]?skip[\])\'"”’」』`]?(?:[\s.。!！?？…]*$|[:\-—–]\s*)',
    re.IGNORECASE,
)


def _is_checkin_skip(cleaned: str) -> bool:
    return bool(cleaned and _CHECKIN_SKIP_RE.match(cleaned))


def _echoes_active_turn(candidate: str, active_turn_text: str) -> bool:
    turn_norm = " ".join(str(active_turn_text or "").split()).lower()
    if not turn_norm:
        return False
    cand_norm = " ".join(str(candidate or "").split()).lower()
    for match in _QUOTED_SPAN_RE.finditer(candidate):
        span = next((g for g in match.groups() if g), "")
        span_clean = " ".join(span.split()).strip(" ….。!！?？,，").lower()
        if len(span_clean) >= 5 and span_clean in turn_norm:
            return True
    if _CJK_RE.search(turn_norm):
        if len(turn_norm) >= 6 and turn_norm in cand_norm:
            return True
        if len(turn_norm) >= 12 and turn_norm[:12] in cand_norm:
            return True
        for i in range(0, max(0, len(turn_norm) - 13)):
            if turn_norm[i : i + 14] in cand_norm:
                return True
        return False
    if len(turn_norm) >= 12 and turn_norm in cand_norm:
        return True
    if len(turn_norm) >= 24 and turn_norm[:24] in cand_norm:
        return True
    turn_words = re.findall(r"[a-z0-9_'-]+", turn_norm)
    cand_words_str = " ".join(re.findall(r"[a-z0-9_'-]+", cand_norm))
    if 3 <= len(turn_words) <= 4:
        phrase = " ".join(turn_words)
        if phrase and phrase in cand_words_str:
            return True
    elif len(turn_words) >= 5:
        for i in range(0, len(turn_words) - 4):
            phrase = " ".join(turn_words[i : i + 5])
            if phrase in cand_words_str:
                return True
    return False


def _contains_raw_tool_paste(
    candidate: str,
    *,
    zh: bool,
    doing: str = "",
    recent_steps: list[str] | None = None,
) -> bool:
    if _RAW_INTERNAL_TOOL_RE.search(candidate) or _RAW_CLI_FLAG_RE.search(candidate):
        return True
    raw_sources = [str(doing or "")] + [str(s or "") for s in (recent_steps or [])]
    cand_low = candidate.lower()
    if zh:
        if _TRUNCATED_ASCII_RE.search(candidate):
            return True
        if _THREE_EN_WORDS_RE.search(candidate):
            return True
        if _EN_CMD_VERB_ARG_RE.search(candidate):
            return True
        for src in raw_sources:
            for m in _ASCII_TWO_WORD_RE.finditer(src):
                phrase = " ".join(m.group(0).split()).lower()
                if len(phrase) >= 5 and phrase in cand_low:
                    return True
        return False

    norm_sources = [" ".join(s.split()).lower() for s in raw_sources if str(s or "").strip()]
    for match in re.finditer(r"([A-Za-z0-9_./-](?:[A-Za-z0-9_./\s-]{4,}))(?:\.\.\.|…)", candidate):
        frag = " ".join(match.group(1).split()).lower()
        if len(frag) >= 6 and any(frag in src for src in norm_sources):
            return True
    for match in _QUOTED_SPAN_RE.finditer(candidate):
        span = next((g for g in match.groups() if g), "")
        span_clean = " ".join(span.split()).strip(" ….。").lower()
        if len(span_clean) >= 12 and any(span_clean in src for src in norm_sources):
            return True
    return False


def _sanitize_proactive_checkin_output(
    raw: str,
    *,
    zh: bool,
    active_turn_text: str = "",
    doing: str = "",
    recent_steps: list[str] | None = None,
) -> str:
    cleaned = _strip_checkin_wrappers(raw)
    if not cleaned or len(cleaned) < _PROACTIVE_CHECKIN_MIN_CHARS or len(cleaned) > _PROACTIVE_CHECKIN_MAX_CHARS:
        return ""
    if cleaned.startswith("{") or cleaned.endswith("}") or '"route"' in cleaned.lower():
        return ""
    if _JSON_BRACE_RE.search(cleaned):
        return ""
    if asst_providers.redact_error_text(cleaned, limit=_PROACTIVE_CHECKIN_MAX_CHARS + 40) != cleaned:
        return ""
    if zh and not _CJK_RE.search(cleaned):
        return ""
    if not zh and _CJK_RE.search(cleaned):
        return ""
    if _CHECKIN_BOILERPLATE_RE.search(cleaned):
        return ""
    if _echoes_active_turn(cleaned, active_turn_text):
        return ""
    if _contains_raw_tool_paste(cleaned, zh=zh, doing=doing, recent_steps=recent_steps):
        return ""
    return cleaned


def _build_proactive_checkin_prompts(
    active_turn_text: str,
    *,
    zh: bool,
    elapsed_s: float = 0.0,
    tool_name: str = "",
    doing: str = "",
    retrying: bool = False,
    recent_steps: list[str] | None = None,
    reasoning_summary: str = "",
    persona_cue: str = "",
) -> tuple[str, str]:
    turn_clip = _clip_line(asst_providers.redact_error_text(active_turn_text, limit=300), 260)
    doing_clip = _clip_line(asst_providers.redact_error_text(doing, limit=120), 100)
    tool_clip = _clip_line(asst_providers.redact_error_text(tool_name, limit=40), 32)
    reason_clip = _clip_line(asst_providers.redact_error_text(reasoning_summary, limit=220), 180)
    persona_clip = asst_providers.redact_error_text(persona_cue, limit=400) if str(persona_cue or "").strip() else ""
    steps_clip = [
        _clip_line(asst_providers.redact_error_text(str(s), limit=120), 100)
        for s in (recent_steps or [])[-4:]
        if str(s or "").strip()
    ]
    dur_hint = _format_duration_natural(elapsed_s, zh=zh) if float(elapsed_s or 0.0) > 0.0 else ""

    if zh:
        sys_parts = ["你在替 Ray 判断是否需要给正在等待任务结果的主人同步一句简短进度，若需要则直接写出这句话。"]
        if persona_clip:
            sys_parts.append(f"人设与语气参考：\n{persona_clip}")
        sys_parts.append(
            "硬性要求：\n"
            "- 先判断这句话是否有实际信息价值：如果目前没有具体进展可说、信息太少只能说空话、或看起来快收尾了，"
            "直接只输出 `SKIP`（安静不打扰胜过凑字数）。\n"
            "- 若值得同步，只输出 1 句简短、口语、有信息量的中文纯文本（不超过 160 字），"
            "不要 markdown、引号、<think> 或列表。\n"
            "- 用日常语言概括当前真实在忙什么，让对方知道进展；不要复述或引用用户原话（聊天软件自带引用头）。\n"
            "- 严禁在中文里夹杂原始或截断的英文工具描述/命令（如 Check if ZSpace...、Install rclone...、pytest -q）；"
            "只保留必要的专有工具名（如 rclone、pytest）并用自然中文说明动作。\n"
            "- 严禁客服/机器人模板词：跟你说一声、还在推进（约、已做 N 步、这一步已跑，也不要报精确的“约 X 分 Y 秒”。\n"
            "示例：\n"
            "- 常规：正在帮你装 rclone 和配极空间同步工具，弄好马上发你。\n"
            "- 重试：接口刚抖了一下，正在重试，稍等一会儿，弄好马上发你。\n"
            "- 无需同步：SKIP"
        )
        lines = [f"当前状态：{'连接重试中' if retrying else '执行中'}"]
        if dur_hint:
            lines.append(f"已耗时参考（仅供判断是否需要同步，请勿照抄数字）：{dur_hint}")
        lines.append(f"用户原始需求（仅供理解上下文，严禁复述或引用）：{turn_clip or '（无）'}")
        if doing_clip or tool_clip:
            lines.append(f"当前动作：{doing_clip or tool_clip}")
        if steps_clip:
            lines.append("最近步骤：" + " | ".join(steps_clip))
        if reason_clip:
            lines.append(f"思考摘要：{reason_clip}")
        return "\n\n".join(sys_parts), "\n".join(lines)

    sys_parts = [
        "You are deciding for Ray whether a brief progress heads-up is genuinely helpful for a waiting user, "
        "and if so writing that single sentence."
    ]
    if persona_clip:
        sys_parts.append(f"Persona & tone cue:\n{persona_clip}")
    sys_parts.append(
        "Strict rules:\n"
        "- First decide if a heads-up actually helps: if there is nothing concrete to share, too little context "
        "to avoid fluff, or the task looks nearly done, reply ONLY `SKIP` (silence beats filler).\n"
        "- Otherwise output ONLY 1 short, casual, informative English sentence in plain text (max 160 chars). "
        "No markdown, no outer quotes, no <think>, no bullet points.\n"
        "- Summarize what is really happening right now in everyday language; NEVER quote or repeat the user's "
        "original message (the chat app already renders a reply quote header).\n"
        "- NEVER paste raw tool names, CLI flags, or truncated step descriptions (e.g. Check if..., --flag).\n"
        "- NEVER use robotic boilerplate ('Quick heads-up', 'step(s) in', 'this step has taken', exact timers).\n"
        "Examples:\n"
        "- Normal: Still setting up rclone and the backup script — I'll send it over as soon as it's ready.\n"
        "- Retrying: Hit a quick connection hiccup — retrying now, I'll send it over as soon as it's ready.\n"
        "- Not helpful: SKIP"
    )
    lines = [f"Status: {'retrying connection' if retrying else 'running'}"]
    if dur_hint:
        lines.append(f"Elapsed hint (for deciding only — DO NOT repeat exact timer): {dur_hint}")
    lines.append(f"Original request (context only — DO NOT repeat or quote): {turn_clip or '(none)'}")
    if doing_clip or tool_clip:
        lines.append(f"Current action: {doing_clip or tool_clip}")
    if steps_clip:
        lines.append("Recent steps: " + " | ".join(steps_clip))
    if reason_clip:
        lines.append(f"Thought summary: {reason_clip}")
    return "\n\n".join(sys_parts), "\n".join(lines)


def generate_proactive_checkin_message(
    controller: Any,
    active_turn_text: str,
    *,
    elapsed_s: float = 0.0,
    step_elapsed_s: float = 0.0,
    tool_name: str = "",
    doing: str = "",
    retrying: bool = False,
    tool_count: int = 0,
    recent_steps: list[str] | None = None,
    reasoning_summary: str = "",
    persona_cue: str | None = None,
    triage_config: dict[str, Any] | None = None,
    timeout_s: float | None = None,
    lang: str = "",
    checkin_index: int = 1,
    runner: Callable[[str], str] | None = None,
) -> str:
    """Ask the fast triage model for SKIP ('') or one natural summary sentence; never fall back to templates."""
    del step_elapsed_s, tool_count, checkin_index
    zh = _resolve_checkin_zh(active_turn_text, lang=lang)
    eff_triage_cfg = _normalize_triage_config(triage_config) if triage_config is not None else load_triage_config()
    cfg_cap = min(float(eff_triage_cfg["timeout_s"]), DEFAULT_PROACTIVE_CHECKIN_TIMEOUT_S)
    if timeout_s is not None:
        total_budget_s = max(0.05, min(float(timeout_s), cfg_cap))
    else:
        total_budget_s = max(0.05, cfg_cap)

    eff_persona = load_persona_cue() if persona_cue is None else str(persona_cue)
    sys_prompt, user_prompt = _build_proactive_checkin_prompts(
        active_turn_text,
        zh=zh,
        elapsed_s=elapsed_s,
        tool_name=tool_name,
        doing=doing,
        retrying=retrying,
        recent_steps=recent_steps,
        reasoning_summary=reasoning_summary,
        persona_cue=eff_persona,
    )

    def _accept_or_skip(raw_reply: str) -> tuple[bool, str]:
        if _is_checkin_skip(_strip_checkin_wrappers(raw_reply)):
            return True, ""
        cleaned = _sanitize_proactive_checkin_output(
            raw_reply,
            zh=zh,
            active_turn_text=active_turn_text,
            doing=doing,
            recent_steps=recent_steps,
        )
        return (True, cleaned) if cleaned else (False, "")

    if runner is not None:
        reply_text, _reasoning, _kind = _invoke_single_text_call(
            sys_prompt,
            user_prompt,
            cfg=None,
            timeout_s=total_budget_s,
            runner=runner,
        )
        if reply_text is None:
            return ""
        decided, text_out = _accept_or_skip(reply_text)
        if decided:
            return text_out
        _log_triage_failure("checkin_rejected", cfg={"provider": "runner", "model": "custom"})
        return ""

    attempts = _resolve_triage_attempts(controller, eff_triage_cfg)
    if not attempts:
        return ""

    started = time.monotonic()
    for idx, (label, cfg) in enumerate(attempts):
        is_last = idx == len(attempts) - 1
        remaining = total_budget_s - (time.monotonic() - started)
        if remaining <= 0.15:
            break
        if not is_last:
            share = 0.5 if total_budget_s < 5.0 else 0.6
            call_budget = max(0.05, min(remaining, total_budget_s * share))
        else:
            call_budget = max(0.05, remaining)
        reply_text, _reasoning, kind = _invoke_single_text_call(
            sys_prompt,
            user_prompt,
            cfg=cfg,
            timeout_s=call_budget,
        )
        if reply_text is not None:
            decided, text_out = _accept_or_skip(reply_text)
            if decided:
                return text_out
            kind = "checkin_rejected"
            _log_triage_failure(kind, cfg=cfg, elapsed_ms=(time.monotonic() - started) * 1000.0)
        if not is_last:
            _log_triage_failure(
                "fast_fallback",
                cfg=cfg,
                detail=f"{label} check-in failed ({kind}); retrying main model",
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )
    return ""


def _normalize_active_workers(active_workers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Filter to live queued/running worker dicts with safe redacted titles and elapsed seconds."""
    if not active_workers:
        return []
    now_ts = time.time()
    out: list[dict[str, Any]] = []
    for item in active_workers:
        if not isinstance(item, dict):
            continue
        raw_status = str(item.get("status") or "running").strip().lower()
        if raw_status in _TERMINAL_WORKER_STATUSES:
            continue
        status = "queued" if raw_status == "queued" else "running"
        wid = str(item.get("id") or "").strip()
        raw_title = str(item.get("title") or "").strip()
        if not raw_title:
            prompt_text = str(item.get("prompt") or "").strip()
            raw_title = prompt_text.splitlines()[0] if prompt_text else wid
        title = _clip_line(asst_providers.redact_error_text(raw_title, limit=80), 28)
        elapsed_s: float | None = None
        raw_elapsed = item.get("elapsed_s")
        if not isinstance(raw_elapsed, bool) and raw_elapsed is not None:
            try:
                cand = float(raw_elapsed)
                if math.isfinite(cand) and cand >= 0.0:
                    elapsed_s = cand
            except (TypeError, ValueError):
                elapsed_s = None
        if elapsed_s is None:
            for ts_key in ("started_at", "created_at"):
                raw_ts = item.get(ts_key)
                if isinstance(raw_ts, bool) or raw_ts is None:
                    continue
                try:
                    ts_val = float(raw_ts)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ts_val) and ts_val > 0.0:
                    elapsed_s = max(0.0, now_ts - ts_val)
                    break
        out.append({"id": wid, "status": status, "title": title or wid or "worker", "elapsed_s": elapsed_s})
    return out


def _format_worker_brief(worker: dict[str, Any], *, zh: bool) -> str:
    title = str(worker.get("title") or worker.get("id") or "worker")
    status = str(worker.get("status") or "running")
    elapsed_s = worker.get("elapsed_s")
    if zh:
        st_label = "排队中" if status == "queued" else "运行中"
        dur = f"·{_format_duration_natural(elapsed_s, zh=True)}" if elapsed_s is not None else ""
        return f"「{title}」（{st_label}{dur}）"
    st_label = "queued" if status == "queued" else "running"
    dur = f", {_format_duration_natural(elapsed_s, zh=False)}" if elapsed_s is not None else ""
    return f'"{title}" ({st_label}{dur})'


def _format_workers_clause(workers: list[dict[str, Any]], *, zh: bool) -> str:
    if not workers:
        return ""
    briefs = [_format_worker_brief(w, zh=zh) for w in workers[:2]]
    if len(workers) == 1:
        return briefs[0]
    if len(workers) == 2:
        return f"{briefs[0]}和{briefs[1]}" if zh else f"{briefs[0]} and {briefs[1]}"
    rest = len(workers) - 2
    if zh:
        return f"{briefs[0]}、{briefs[1]}等 {len(workers)} 个后台任务"
    return f"{briefs[0]}, {briefs[1]}, and {rest} other background worker(s)"


def _extract_last_assistant_reply(recent_conversation: list[dict[str, str]] | None) -> str:
    if not recent_conversation:
        return ""
    for item in reversed(recent_conversation):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role in ("assistant", "ray"):
            txt = str(item.get("text") or item.get("content") or "").strip()
            if txt:
                return txt
        for key in ("assistant", "reply"):
            txt = str(item.get(key) or "").strip()
            if txt:
                return txt
    return ""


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
    else:
        step_snip = ""

    dur_text = _format_duration_natural(elapsed_s, zh=zh)
    return task_snip, step_snip, dur_text


def build_live_status_reply(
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
    active_workers: list[dict[str, Any]] | None = None,
    persona_cue: str = "",
    recent_conversation: list[dict[str, str]] | None = None,
    triage_config: dict[str, Any] | None = None,
    is_peer_bot: bool = False,
) -> str:
    """Synthesize a concise, natural real-time status answer covering foreground and active workers."""
    del persona_cue, triage_config, is_peer_bot
    zh = _prefer_zh(incoming_text)
    eff_prev = previous_reply or _extract_last_assistant_reply(recent_conversation)
    workers = _normalize_active_workers(active_workers)
    _task_snip, step_snip, dur_text = _describe_live_progress(
        zh=zh,
        active_turn_text=active_turn_text,
        active_doing=active_doing,
        active_tool_count=active_tool_count,
        active_recent_steps=active_recent_steps,
        active_reasoning=active_reasoning,
        elapsed_s=elapsed_s,
        retrying=retrying,
    )
    if workers:
        workers_clause = _format_workers_clause(workers, zh=zh)
        if zh:
            if retrying:
                fg = f"前台刚在重试模型连接（{dur_text}）"
            elif step_snip:
                fg = f"前台正在「{step_snip}」（{dur_text}）"
            else:
                fg = f"前台还在处理当前任务（{dur_text}）"
            candidates = [
                f"{fg}，后台还有{workers_clause}在推进，有结果马上发你。",
                f"{fg}；同时后台跑着{workers_clause}，完事一并回传。",
            ]
            return _pick_non_repeating(candidates, eff_prev)

        if retrying:
            fg = f"up front I'm retrying the model connection ({dur_text})"
        elif step_snip:
            fg = f'up front I\'m at "{step_snip}" ({dur_text})'
        else:
            fg = f"up front I'm wrapping up your previous task ({dur_text})"
        candidates = [
            f"{fg}, and in the background {workers_clause} are still going — I'll update you once they land.",
            (
                f"{fg}; meanwhile {workers_clause} are in the background "
                "and I'll report back as soon as anything finishes."
            ),
        ]
        return _pick_non_repeating(candidates, eff_prev)

    if zh:
        if retrying:
            candidates = [
                f"刚碰上连接抖动，正在重试模型连接（{dur_text}），连上就继续推进。",
                f"目前在自动重试连接（{dur_text}），一恢复就会把结果发你。",
            ]
        elif step_snip:
            candidates = [
                f"眼下正在「{step_snip}」（{dur_text}），跑完立刻告诉你。",
                f"还在忙着呢，刚推进到「{step_snip}」（{dur_text}），完事立刻回传。",
                f"正在推进中，当前步骤是「{step_snip}」（{dur_text}），有结果马上发你。",
            ]
        else:
            candidates = [
                f"还在处理中（{dur_text}），弄完第一时间发你。",
                f"正在跟进你上一条请求（{dur_text}），还没停下，完成后马上告诉你。",
                f"手头还在分析收尾（{dur_text}），好了一定马上回你。",
            ]
        return _pick_non_repeating(candidates, eff_prev)

    if retrying:
        candidates = [
            f"Currently retrying the model connection ({dur_text}) — I'll continue as soon as it reconnects.",
            f"Hitting a temporary connection retry ({dur_text}) — I'll report back right after it recovers.",
        ]
    elif step_snip:
        candidates = [
            f'Currently at "{step_snip}" ({dur_text}). I\'ll report back as soon as it\'s done.',
            f'Still in progress — latest step is "{step_snip}" ({dur_text}). I\'ll update you once it finishes.',
            f'Working through "{step_snip}" right now ({dur_text}) — I\'ll share the result once ready.',
        ]
    else:
        candidates = [
            f"Still working on your previous request ({dur_text}). I'll let you know as soon as it finishes.",
            f"Currently wrapping things up ({dur_text}) — I'll send the result once ready.",
            f"Still in progress ({dur_text}) — I'll ping you right away when it's done.",
        ]
    return _pick_non_repeating(candidates, eff_prev)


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
    """Backwards-compatible wrapper delegating to `build_live_status_reply`."""
    return build_live_status_reply(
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
    active_workers: list[dict[str, Any]] | None = None,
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

    status = build_live_status_reply(
        incoming_text,
        active_turn_text=active_turn_text,
        active_doing=active_doing,
        active_tool_count=active_tool_count,
        active_recent_steps=active_recent_steps,
        active_reasoning=active_reasoning,
        elapsed_s=elapsed_s,
        retrying=retrying,
        previous_reply=previous_reply,
        active_workers=active_workers,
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
    active_workers: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Deterministic safe fallback when side-channel LLM triage fails, times out, or is unavailable."""
    if is_peer_bot:
        return {"route": "defer", "ack": "", "reply": ""}
    if is_natural_interrupt_request(incoming_text):
        return {
            "route": "interrupt",
            "ack": default_interrupt_ack(
                incoming_text,
                previous_reply=previous_reply,
                active_turn_text=active_turn_text,
            ),
            "reply": "",
        }
    if is_pure_status_query(incoming_text):
        return {
            "route": "quick_reply",
            "ack": "",
            "reply": build_live_status_reply(
                incoming_text,
                active_turn_text=active_turn_text,
                active_doing=active_doing,
                active_tool_count=active_tool_count,
                active_recent_steps=active_recent_steps,
                active_reasoning=active_reasoning,
                elapsed_s=elapsed_s,
                retrying=retrying,
                previous_reply=previous_reply,
                active_workers=active_workers,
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
                active_workers=active_workers,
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
            if route == "steer_worker":
                raw_wid = obj.get("target_worker_id")
                if not isinstance(raw_wid, str):
                    raw_wid = obj.get("worker_id")
                raw_msg = obj.get("worker_message")
                if not isinstance(raw_msg, str):
                    raw_msg = obj.get("message")
                return {
                    "route": "steer_worker",
                    "ack": ack,
                    "reply": "",
                    "target_worker_id": raw_wid.strip() if isinstance(raw_wid, str) else "",
                    "worker_message": raw_msg.strip() if isinstance(raw_msg, str) else "",
                }
            if route == "spawn_worker":
                raw_title = obj.get("worker_title")
                if not isinstance(raw_title, str):
                    raw_title = obj.get("title")
                raw_prompt = obj.get("worker_prompt")
                if not isinstance(raw_prompt, str):
                    raw_prompt = obj.get("prompt")
                return {
                    "route": "spawn_worker",
                    "ack": ack,
                    "reply": "",
                    "worker_title": raw_title.strip() if isinstance(raw_title, str) else "",
                    "worker_prompt": raw_prompt.strip() if isinstance(raw_prompt, str) else "",
                }
            return {"route": route, "ack": ack, "reply": reply}
    return None


def _finalize_triage_decision(
    parsed: dict[str, str],
    incoming_text: str,
    *,
    active_workers: list[dict[str, Any]] | None = None,
    active_turn_text: str = "",
    previous_reply: str = "",
    is_peer_bot: bool = False,
) -> dict[str, str]:
    """Enforce peer-bot redlines and strict worker payload/ID validation on parsed routes."""
    route = str(parsed.get("route") or "").strip().lower()
    if is_peer_bot and route in _PEER_BOT_BLOCKED_ROUTES:
        return {"route": "defer", "ack": "", "reply": ""}

    if route == "steer_worker":
        active_ids = {w["id"] for w in _normalize_active_workers(active_workers) if w["id"]}
        target_id = str(parsed.get("target_worker_id") or "").strip()
        worker_msg = str(parsed.get("worker_message") or "").strip()
        if target_id not in active_ids or not worker_msg:
            return {
                "route": "defer",
                "ack": default_defer_ack(
                    incoming_text,
                    previous_reply=previous_reply,
                    active_turn_text=active_turn_text,
                    is_question=is_question_like(incoming_text),
                ),
                "reply": "",
            }
        return {
            "route": "steer_worker",
            "ack": str(parsed.get("ack") or "").strip(),
            "reply": "",
            "target_worker_id": target_id,
            "worker_message": worker_msg,
        }

    if route == "spawn_worker":
        worker_title = _clip_line(str(parsed.get("worker_title") or ""), 80)
        worker_prompt = str(parsed.get("worker_prompt") or "").strip()
        if not worker_title or not worker_prompt:
            return {
                "route": "defer",
                "ack": default_defer_ack(
                    incoming_text,
                    previous_reply=previous_reply,
                    active_turn_text=active_turn_text,
                    is_question=is_question_like(incoming_text),
                ),
                "reply": "",
            }
        return {
            "route": "spawn_worker",
            "ack": str(parsed.get("ack") or "").strip(),
            "reply": "",
            "worker_title": worker_title,
            "worker_prompt": worker_prompt,
        }

    return {
        "route": route,
        "ack": str(parsed.get("ack") or "").strip(),
        "reply": str(parsed.get("reply") or "").strip(),
    }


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
    active_workers: list[dict[str, Any]] | None = None,
    persona_cue: str = "",
    recent_conversation: list[dict[str, str]] | None = None,
    is_peer_bot: bool = False,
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
    persona_clip = asst_providers.redact_error_text(persona_cue, limit=400) if str(persona_cue or "").strip() else ""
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

    conv_lines: list[str] = []
    for turn in (recent_conversation or [])[-6:]:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip().lower()
        if role:
            body = _clip_line(
                asst_providers.redact_error_text(str(turn.get("text") or turn.get("content") or ""), limit=180),
                160,
            )
            if body:
                label = "User" if role in ("user", "owner", "human") else "Ray"
                conv_lines.append(f"{label}: {body}")
        else:
            u = _clip_line(asst_providers.redact_error_text(str(turn.get("user") or ""), limit=140), 120)
            a = _clip_line(
                asst_providers.redact_error_text(str(turn.get("assistant") or turn.get("reply") or ""), limit=180),
                160,
            )
            if u or a:
                conv_lines.append(f"User: {u} -> Ray: {a}")

    live_workers = _normalize_active_workers(active_workers)
    worker_lines: list[str] = []
    for w in live_workers:
        dur = _format_duration_natural(w["elapsed_s"], zh=zh) if w["elapsed_s"] is not None else ""
        dur_tag = f", {dur}" if dur else ""
        worker_lines.append(f'- id={w["id"] or "(none)"} | status={w["status"]}{dur_tag} | title={w["title"]}')

    if zh:
        sys_parts = [
            "你是 Ray 的并行听觉分诊器。Ray 当前正在执行后台任务，此时对方发来了新消息。",
        ]
        if persona_clip:
            sys_parts.append(f"人设与语气摘要（回复须保持同人设、自然口语）：\n{persona_clip}")
        sys_parts.append(
            "你没有任何工具可用，只输出一个严格的 JSON 对象，不要附加解释文字：\n"
            '{"route": "quick_reply"|"steer"|"steer_worker"|"spawn_worker"|"interrupt"|"defer", '
            '"ack": "简短自然的确认", "reply": "仅 quick_reply 填写", '
            '"target_worker_id": "仅 steer_worker 填写活跃 worker id", '
            '"worker_message": "仅 steer_worker 填写发给该 worker 的简洁指令", '
            '"worker_title": "仅 spawn_worker 填写简短标题", '
            '"worker_prompt": "仅 spawn_worker 填写带必要上下文的独立简报"}\n\n'
            "分诊规则（必须像真人助理一样自然，严禁机械模板腔）：\n"
            '- "quick_reply"：进度/状态追问（同时交代前台与活跃后台任务）、情绪吐槽、元沟通、纠正互动方式'
            "（如“别塞任务里”）、闲聊、致谢或无需跑工具即可答复的轻量提问；"
            "结合近期对话与人设直接自然答复在 reply 中，ack 留空。\n"
            '- "steer"：明确针对当前前台主任务的补充需求、纠偏、约束或追加要求'
            "（如“顺便把英文版也改了”“先别推送”）。在 ack 里写 1 句简短自然的真人确认。\n"
            '- "steer_worker"：明确针对下方某一个活跃后台 worker 的补充或纠偏；'
            "target_worker_id 必须逐字命中下方活跃 worker 列表中的 id，并填写简洁的 worker_message；"
            "如果不确定对应哪个 worker，改选 defer。\n"
            '- "spawn_worker"：**宁合勿拆**：只有明确与当前主任务及所有活跃任务零耦合且需耗时执行的新任务'
            "才可 spawn_worker；任何跨任务关联、需连续思考或拿不准关联度的请求一律留给主脑 defer 或 steer。"
            "选用时填写简短 worker_title 与包含完整上下文简报的 worker_prompt。\n"
            '- "interrupt"：用户明确要求立刻叫停当前主任务、切换话题或方向（如“先停一下听我说”）。\n'
            '- "defer"：排入主脑队列等待当前任务收尾后处理，并在 ack 里自然说明手头在忙什么。\n'
            "绝对不要因为拿不准就把提问、吐槽或元沟通误判为 steer；拿不准时宁可 quick_reply 或 defer。"
        )
        if is_peer_bot:
            sys_parts.append("安全约束：当前发言方是 peer bot，严禁选择 interrupt、steer_worker 或 spawn_worker。")
        sys_prompt = "\n\n".join(sys_parts)

        lines = [
            f"当前主任务：{task_clip or '（正在执行中）'}",
            f"已运行时长：{dur_text} | 已执行工具次数：{max(0, int(active_tool_count))}",
        ]
        if doing_str:
            lines.append(f"当前阶段：{doing_str}")
        if reason_clip:
            lines.append(f"最新进展/思考摘要：{reason_clip}")
        if steps:
            lines.append("最近步骤：" + " | ".join(steps))
        if worker_lines:
            lines.append("当前活跃后台 worker：\n" + "\n".join(worker_lines))
        if conv_lines:
            lines.append("近期主对话摘要：\n" + "\n".join(conv_lines))
        if side_lines:
            lines.append("近期忙时对话（注意衔接上下文，避免重复措辞）：\n" + "\n".join(side_lines))
        if recall_clip:
            lines.append(f"相关记忆（只读参考）：\n{recall_clip}")
        lines.append(f"刚发来的新消息：\n{incoming_clip}")
        return sys_prompt, "\n".join(lines)

    sys_parts = [
        "You are Ray's concurrent listening triage classifier. Ray is busy executing an active task and "
        "a new message just arrived.",
    ]
    if persona_clip:
        sys_parts.append(f"Persona & tone cue (stay in character, natural voice):\n{persona_clip}")
    sys_parts.append(
        "You have NO tools. Reply with ONLY one strict JSON object and no extra prose:\n"
        '{"route": "quick_reply"|"steer"|"steer_worker"|"spawn_worker"|"interrupt"|"defer", '
        '"ack": "brief natural ack", "reply": "only for quick_reply", '
        '"target_worker_id": "only for steer_worker, exact active worker id", '
        '"worker_message": "only for steer_worker, concise instruction", '
        '"worker_title": "only for spawn_worker, short title", '
        '"worker_prompt": "only for spawn_worker, self-contained brief with context"}\n\n'
        "Routing rules (sound like a natural human assistant, never robotic templates):\n"
        '- "quick_reply": status/progress inquiries (cover both foreground task and active background workers), '
        "meta-communication, complaints about interaction style, thanks, casual chat, or lightweight questions "
        "answerable without tools — answer directly in `reply` using persona and conversation context; "
        "leave `ack` empty.\n"
        '- "steer": explicit supplements, constraints, or corrections to the SAME foreground active task. '
        "Write one brief, context-aware confirmation in `ack`.\n"
        '- "steer_worker": explicit follow-up or correction aimed at one specific active background worker '
        "listed below; `target_worker_id` MUST exactly match a listed active worker id and `worker_message` "
        "must be concise. If unsure which worker, choose `defer`.\n"
        '- "spawn_worker": prefer consolidating over splitting: ONLY choose `spawn_worker` for a new task '
        "that is clearly decoupled (zero coupling) from the active task and all active workers AND genuinely "
        "time-consuming. Any cross-task dependency, continuous thinking, or uncertain coupling MUST stay with "
        "the main brain via `defer` or `steer`. Provide `worker_title` and a contextual `worker_prompt`.\n"
        '- "interrupt": the user explicitly wants to stop/pause the current turn right now to switch topic or '
        "direction.\n"
        '- "defer": queue for the main brain to handle right after the current task wraps up.\n'
        "Never default ambiguous questions, complaints, or meta-comments to steer; prefer quick_reply or defer."
    )
    if is_peer_bot:
        sys_parts.append("Safety rule: sender is a peer bot — never return interrupt, steer_worker, or spawn_worker.")
    sys_prompt = "\n\n".join(sys_parts)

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
    if worker_lines:
        lines.append("Active background workers:\n" + "\n".join(worker_lines))
    if conv_lines:
        lines.append("Recent conversation context:\n" + "\n".join(conv_lines))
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


def _cfg_identity(cfg: dict[str, Any] | None) -> tuple[str, str, str, str]:
    if not isinstance(cfg, dict):
        return ("", "", "", "")
    return (
        str(cfg.get("provider") or "").strip().lower(),
        str(cfg.get("api_base") or "").strip().rstrip("/"),
        str(cfg.get("model") or "").strip(),
        str(cfg.get("profile_name") or "").strip().lower(),
    )


def _resolve_triage_attempts(
    controller: Any,
    triage_cfg: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    """Resolve ordered `(label, cfg)` attempts: optional fast profile/model first, then main."""
    base_cfg = _extract_base_cfg(controller)
    profile_name = str(triage_cfg.get("profile") or "").strip()
    model_override = str(triage_cfg.get("model") or "").strip()

    if profile_name:
        bridge_url = (
            str(base_cfg.get("api_base") or "")
            if (base_cfg is not None and _is_subscription_bridge(base_cfg))
            else ""
        )
        try:
            overrides = asst_providers.ProviderStore().profile_overrides_by_name(
                profile_name,
                model=(model_override or None),
                bridge_url=bridge_url,
            )
            fast_cfg = dict(overrides)
        except Exception as exc:  # noqa: BLE001
            _log_triage_failure(
                "fast_profile_error",
                cfg={"provider": "profile", "model": profile_name},
                detail=f"{type(exc).__name__}: {exc}",
            )
            return [("main", base_cfg)] if base_cfg else []
        attempts: list[tuple[str, dict[str, Any]]] = [("fast", fast_cfg)]
        if base_cfg and _cfg_identity(fast_cfg) != _cfg_identity(base_cfg):
            attempts.append(("main", base_cfg))
        return attempts

    if model_override and base_cfg:
        fast_cfg = dict(base_cfg)
        base_model = str(base_cfg.get("model") or "").strip()
        if _is_subscription_bridge(base_cfg) and "/" not in model_override and "/" in base_model:
            backend = base_model.partition("/")[0]
            fast_cfg["model"] = f"{backend}/{model_override}"
        else:
            fast_cfg["model"] = model_override
        if _cfg_identity(fast_cfg) != _cfg_identity(base_cfg):
            return [("fast", fast_cfg), ("main", base_cfg)]
        return [("main", base_cfg)]

    return [("main", base_cfg)] if base_cfg else []


def _invoke_single_text_call(
    sys_prompt: str,
    user_prompt: str,
    *,
    cfg: dict[str, Any] | None,
    timeout_s: float,
    runner: Callable[[str], str] | None = None,
) -> tuple[str | None, str, str]:
    """Run one bounded zero-tool side-channel call and return `(reply_text, reasoning_text, failure_kind)`."""
    eff_timeout_s = max(0.05, float(timeout_s))
    is_bridge = bool(runner is None and cfg is not None and _is_subscription_bridge(cfg))
    acquired_bridge = False
    if is_bridge:
        if not _BRIDGE_TRIAGE_SEM.acquire(blocking=False):
            _log_triage_failure("bridge_busy", cfg=cfg)
            return None, "", "bridge_busy"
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
            assert cfg is not None
            with tempfile.TemporaryDirectory(prefix="ray-triage-") as td:
                h = Path(td) / "triage"
                h.mkdir()
                triage_cfg = _build_triage_agent_cfg(cfg, td, timeout_s=eff_timeout_s)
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
    if not done.wait(timeout=eff_timeout_s):
        timed_out.set()
        agent = agent_holder[0]
        if agent is not None:
            with contextlib.suppress(Exception):
                agent.cancel()
        _log_triage_failure("timeout", cfg=cfg, elapsed_ms=(time.monotonic() - t0) * 1000.0)
        return None, "", "timeout"
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if result_box[0] is None:
        _log_triage_failure("provider_error", cfg=cfg, detail=err_box[0], elapsed_ms=elapsed_ms)
        return None, "", "provider_error"
    return result_box[0], reasoning_box[0], ""


def _invoke_single_triage_call(
    sys_prompt: str,
    user_prompt: str,
    *,
    cfg: dict[str, Any] | None,
    timeout_s: float,
    runner: Callable[[str], str] | None = None,
) -> tuple[dict[str, str] | None, str]:
    """Run one bounded zero-tool triage call and parse JSON from reply or reasoning text."""
    t0 = time.monotonic()
    reply_text, reasoning_text, failure_kind = _invoke_single_text_call(
        sys_prompt,
        user_prompt,
        cfg=cfg,
        timeout_s=timeout_s,
        runner=runner,
    )
    if reply_text is None:
        return None, failure_kind
    parsed = _parse_triage_json(reply_text)
    if parsed is None and reasoning_text:
        parsed = _parse_triage_json(reasoning_text)
    if parsed is None:
        kind = "empty_reply" if not (reply_text.strip() or reasoning_text.strip()) else "parse_failed"
        _log_triage_failure(kind, cfg=cfg, elapsed_ms=(time.monotonic() - t0) * 1000.0)
        return None, kind
    return parsed, ""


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
    active_workers: list[dict[str, Any]] | None = None,
    persona_cue: str = "",
    recent_conversation: list[dict[str, str]] | None = None,
    triage_config: dict[str, Any] | None = None,
) -> dict[str, str] | None:
    """Classify a busy-turn inbound message across 6 routes with optional fast-track fallback."""
    prev_reply = ""
    if recent_side_exchanges:
        prev_reply = str((recent_side_exchanges[-1] or {}).get("reply") or "")
    if not prev_reply:
        prev_reply = _extract_last_assistant_reply(recent_conversation)

    # Deterministic human fast paths avoid LLM latency and failure risk.
    if runner is None and not is_peer_bot:
        if is_natural_interrupt_request(incoming_text):
            return {
                "route": "interrupt",
                "ack": default_interrupt_ack(
                    incoming_text,
                    previous_reply=prev_reply,
                    active_turn_text=active_turn_text,
                ),
                "reply": "",
            }
        if is_pure_status_query(incoming_text):
            return {
                "route": "quick_reply",
                "ack": "",
                "reply": build_live_status_reply(
                    incoming_text,
                    active_turn_text=active_turn_text,
                    active_doing=active_doing,
                    active_tool_count=active_tool_count,
                    active_recent_steps=active_recent_steps,
                    active_reasoning=active_reasoning,
                    elapsed_s=elapsed_s,
                    retrying=retrying,
                    previous_reply=prev_reply,
                    active_workers=active_workers,
                    persona_cue=persona_cue,
                    recent_conversation=recent_conversation,
                    triage_config=triage_config,
                    is_peer_bot=False,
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
        active_workers=active_workers,
        persona_cue=persona_cue,
        recent_conversation=recent_conversation,
        is_peer_bot=is_peer_bot,
    )

    eff_triage_cfg = _normalize_triage_config(triage_config) if triage_config is not None else load_triage_config()
    if timeout_s is not None:
        total_budget_s = max(0.05, float(timeout_s))
    else:
        total_budget_s = float(eff_triage_cfg["timeout_s"])

    if runner is not None:
        parsed, _kind = _invoke_single_triage_call(
            sys_prompt,
            user_prompt,
            cfg=None,
            timeout_s=total_budget_s,
            runner=runner,
        )
        if parsed is None:
            return None
        return _finalize_triage_decision(
            parsed,
            incoming_text,
            active_workers=active_workers,
            active_turn_text=active_turn_text,
            previous_reply=prev_reply,
            is_peer_bot=is_peer_bot,
        )

    attempts = _resolve_triage_attempts(controller, eff_triage_cfg)
    if not attempts:
        _log_triage_failure("missing_config")
        return None

    started = time.monotonic()
    for idx, (label, cfg) in enumerate(attempts):
        is_last = idx == len(attempts) - 1
        remaining = max(0.05, total_budget_s - (time.monotonic() - started))
        if not is_last:
            share = 0.5 if total_budget_s < 5.0 else 0.6
            call_budget = max(0.05, total_budget_s * share)
        else:
            call_budget = remaining
        parsed, kind = _invoke_single_triage_call(
            sys_prompt,
            user_prompt,
            cfg=cfg,
            timeout_s=call_budget,
        )
        if parsed is not None:
            return _finalize_triage_decision(
                parsed,
                incoming_text,
                active_workers=active_workers,
                active_turn_text=active_turn_text,
                previous_reply=prev_reply,
                is_peer_bot=is_peer_bot,
            )
        if not is_last:
            _log_triage_failure(
                "fast_fallback",
                cfg=cfg,
                detail=f"{label} failed ({kind}); retrying main model",
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )
    return None
