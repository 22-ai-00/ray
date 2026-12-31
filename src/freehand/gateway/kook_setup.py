"""KOOK bot guided setup wizard, token verification, and invite URL builder."""
from __future__ import annotations

import getpass
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from freehand import net
from freehand.assistant import i18n
from freehand.assistant import providers as asst_providers
from freehand.gateway.adapters.kook import DEFAULT_API_BASE
from freehand.gateway.security import ChannelStore

KOOK_DEV_PORTAL_URL = "https://developer.kookapp.cn/app/index"
_KOOK_OAUTH_URL = "https://www.kookapp.cn/app/oauth2/authorize"


def _sanitize_error(text: str, token: str = "") -> str:
    cleaned = " ".join(str(text or "").split())
    if token:
        cleaned = cleaned.replace(token, "<redacted>")
    return asst_providers.redact_error_text(cleaned)[:220]


def verify_kook_token(
    token: str,
    *,
    api_base: str = DEFAULT_API_BASE,
    opener: Any = None,
) -> dict[str, Any]:
    """Verify a KOOK bot token via GET /api/v3/user/me and return redacted bot metadata."""
    clean_token = str(token or "").strip()
    if not clean_token:
        return {"ok": False, "bot_id": "", "username": "", "identify_num": "", "error": "empty token"}
    url = f"{str(api_base or DEFAULT_API_BASE).rstrip('/')}/user/me"
    req = urllib.request.Request(url, method="GET", headers={"Authorization": f"Bot {clean_token}"})
    open_fn = opener if opener is not None else net.urlopen
    try:
        with open_fn(req, timeout=15.0) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        err_msg = ""
        try:
            body = json.loads((exc.read() or b"{}").decode("utf-8", errors="replace") or "{}")
            if isinstance(body, dict):
                err_msg = str(body.get("message") or "")
        except Exception:  # noqa: BLE001
            pass
        detail = _sanitize_error(err_msg or str(exc.reason or exc), clean_token)
        return {
            "ok": False,
            "bot_id": "",
            "username": "",
            "identify_num": "",
            "error": f"HTTP {exc.code}: {detail}" if detail else f"HTTP {exc.code}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "bot_id": "",
            "username": "",
            "identify_num": "",
            "error": _sanitize_error(f"{type(exc).__name__}: {exc}", clean_token),
        }

    try:
        payload = json.loads((raw or b"{}").decode("utf-8") or "{}")
    except ValueError:
        return {"ok": False, "bot_id": "", "username": "", "identify_num": "", "error": "invalid JSON response"}
    if not isinstance(payload, dict):
        return {"ok": False, "bot_id": "", "username": "", "identify_num": "", "error": "invalid response envelope"}
    if payload.get("code") not in (None, 0):
        err_msg = _sanitize_error(str(payload.get("message") or f"code={payload.get('code')}"), clean_token)
        return {"ok": False, "bot_id": "", "username": "", "identify_num": "", "error": err_msg}
    data = payload.get("data")
    if not isinstance(data, dict) or not data.get("bot"):
        return {
            "ok": False,
            "bot_id": "",
            "username": "",
            "identify_num": "",
            "error": "token does not belong to a KOOK bot account",
        }
    return {
        "ok": True,
        "bot_id": str(data.get("id") or "").strip(),
        "username": str(data.get("username") or "").strip(),
        "identify_num": str(data.get("identify_num") or "").strip(),
        "error": "",
    }


def build_kook_invite_url(client_id: str, *, permissions: int = 0) -> str:
    """Build a URL-encoded KOOK OAuth2 bot invite link, or '' when client_id is blank."""
    cid = str(client_id or "").strip()
    if not cid:
        return ""
    query = urllib.parse.urlencode(
        {
            "id": cid,
            "permissions": int(permissions),
            "client_id": cid,
            "response_type": "code",
            "scope": "bot",
        }
    )
    return f"{_KOOK_OAUTH_URL}?{query}"


def run_kook_guided_setup(
    *,
    token: str = "",
    token_env: str = "",
    client_id: str = "",
    owner_id: str = "",
    require_mention_in_groups: bool = True,
    reload_gateway: bool = True,
    home_root: Path | None = None,
    input_fn: Callable[[str], str] | None = None,
    secret_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    opener: Any = None,
    lang: str | None = None,
) -> dict[str, Any]:
    """Guide KOOK bot configuration, verify the token, persist 0600 config, and optionally reload Hub."""
    del input_fn  # Retained for shared setup wizard signature compatibility.
    eff_lang = lang if lang in i18n.SUPPORTED_LANGUAGES else i18n.resolve_language(home_root)
    t = lambda zh_s, en_s: i18n.tr(zh_s, en_s, lang=eff_lang)
    out_fn = output_fn or (lambda line: print(line, flush=True))
    ask_secret = secret_fn or getpass.getpass

    out_fn(t(f"KOOK 开发者后台：{KOOK_DEV_PORTAL_URL}", f"KOOK Developer Portal: {KOOK_DEV_PORTAL_URL}"))
    out_fn(
        t(
            "1. 打开开发者后台并新建应用\n"
            "2. 进入「机器人」标签页，将连接模式设为 WebSocket\n"
            "3. 复制 Bot Token（不会回显）",
            "1. Open the portal and create a new application\n"
            "2. Go to the Bot tab and select WebSocket connection mode\n"
            "3. Copy the Bot Token (input is masked)",
        )
    )

    clean_env = str(token_env or "").strip()
    if clean_env:
        raw_token = os.environ.get(clean_env, "").strip()
        if not raw_token:
            msg = t(
                f"环境变量 `{clean_env}` 为空或未设置，未保存任何配置。",
                f"Environment variable `{clean_env}` is unset or empty; nothing was saved.",
            )
            out_fn(msg)
            return {
                "ok": False,
                "platform": "kook",
                "error": msg,
                "token_source": f"env:{clean_env}",
                "token_masked": "",
            }
    elif str(token or "").strip():
        raw_token = str(token).strip()
    else:
        raw_token = str(ask_secret(t("请输入 KOOK Bot Token：", "Enter KOOK Bot Token: ")) or "").strip()

    if not raw_token:
        msg = t("未提供 KOOK Bot Token，未保存任何配置。", "No KOOK Bot Token provided; nothing was saved.")
        out_fn(msg)
        return {"ok": False, "platform": "kook", "error": msg, "token_masked": ""}

    token_masked = asst_providers.mask_secret(raw_token)
    info = verify_kook_token(raw_token, opener=opener)
    if not info.get("ok"):
        err = _sanitize_error(str(info.get("error") or "verification failed"), raw_token)
        msg = t(f"KOOK Token 校验失败：{err}", f"KOOK token verification failed: {err}")
        out_fn(msg)
        return {
            "ok": False,
            "platform": "kook",
            "error": msg,
            "token_masked": token_masked,
        }

    bot_id = str(info.get("bot_id") or "").strip()
    username = str(info.get("username") or "").strip()
    identify_num = str(info.get("identify_num") or "").strip()

    ch_path = (Path(home_root).expanduser() / "channels.json") if home_root is not None else None
    store = ChannelStore(ch_path)
    cfg = store.adapter_config("kook")
    cfg["enabled"] = True
    cfg["require_mention_in_groups"] = bool(require_mention_in_groups)
    if bot_id:
        cfg["bot_user_id"] = bot_id
    if clean_env:
        cfg.pop("bot_token", None)
        cfg["bot_token_env"] = clean_env
    else:
        cfg.pop("bot_token_env", None)
        cfg["bot_token"] = raw_token
    store.set_adapter_config("kook", cfg)

    owner_paired = False
    clean_owner = str(owner_id or "").strip()
    if clean_owner:
        store.allow_owner("kook", clean_owner)
        owner_paired = True

    invite_url = build_kook_invite_url(client_id)
    reloaded = False
    if reload_gateway and home_root is None:
        try:
            from freehand.attach import discover_hub

            reload_res = discover_hub().request("/api/gateway/reload", {})
            reloaded = bool(isinstance(reload_res, dict) and reload_res.get("ok"))
        except Exception:  # noqa: BLE001
            reloaded = False

    bot_label = f"{username}#{identify_num}" if username and identify_num else (username or bot_id or "bot")
    out_fn(
        t(
            f"✅ KOOK 机器人 `{bot_label}` 已验证并保存到 `0600` {store.path}（Token: {token_masked}）。",
            f"✅ KOOK bot `{bot_label}` verified and saved to `0600` {store.path} (Token: {token_masked}).",
        )
    )
    if owner_paired:
        out_fn(t(f"✅ 已将 `{clean_owner}` 加入 KOOK 主人白名单。", f"✅ Added `{clean_owner}` to KOOK owners."))
    else:
        out_fn(
            t(
                "提示：请私聊机器人获取配对码后执行 `ray gateway approve <CODE>`。",
                "Hint: DM the bot for a pairing code and run `ray gateway approve <CODE>`.",
            )
        )
    if invite_url:
        out_fn(t(f"机器人邀请链接：{invite_url}", f"Bot invite URL: {invite_url}"))
    if reloaded:
        out_fn(t("✅ 已热重载运行中的网关。", "✅ Hot-reloaded the running gateway."))

    return {
        "ok": True,
        "platform": "kook",
        "bot_id": bot_id,
        "username": username,
        "identify_num": identify_num,
        "token_source": f"env:{clean_env}" if clean_env else "config",
        "token_masked": token_masked,
        "require_mention_in_groups": bool(require_mention_in_groups),
        "owner_paired": owner_paired,
        "invite_url": invite_url,
        "reloaded": reloaded,
        "config_path": str(store.path),
    }


__all__ = [
    "KOOK_DEV_PORTAL_URL",
    "build_kook_invite_url",
    "run_kook_guided_setup",
    "verify_kook_token",
]
