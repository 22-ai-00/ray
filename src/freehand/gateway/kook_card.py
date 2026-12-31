"""KOOK CardMessage JSON and KMarkdown builders for rich replies and inbound text extraction."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

from freehand.gateway.chunking import _update_fence, chunk_markdown, detect_table_end, split_table_row
from freehand.gateway.feishu_card import collect_local_image_paths
from freehand.gateway.types import Attachment

logger = logging.getLogger(__name__)

MAX_KOOK_CARD_CHARS = 7500
MAX_KOOK_SECTION_CHARS = 4800
MAX_KOOK_MODULES = 48

_MAX_IMAGE_GROUP_SIZE = 9
_MAX_PARAGRAPH_FIELDS = 48
_MAX_PARAGRAPH_CELL_CHARS = 180
_MAX_PARAGRAPH_ROW_CHARS = 300
_MAX_HEADER_CHARS = 100
_MAX_LOCAL_IMAGES = 18
_MAX_PROCESS_PANEL_CHARS = 1200

_ATX_HEADING_RE = re.compile(r"^[ ]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_TASK_ITEM_RE = re.compile(r"^([ \t]*)[-*+][ \t]+\[([ xX])\][ \t]+(.*)$")
_HR_RE = re.compile(r"^[ ]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_FONT_TAG_RE = re.compile(r"</?font(?:\s+[^>]*)?>", re.IGNORECASE)
_BR_RE = re.compile(r"(?i)<br\s*/?>")
_KOOK_TOKEN_RE = re.compile(r"\((met|chn|rol|emj)\)[^()\n]{1,64}\(\1\)")


def _is_fully_bold(text: str) -> bool:
    return len(text) > 4 and text.startswith("**") and text.endswith("**") and "**" not in text[2:-2]


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad_cell(text: str, target_width: int, align: str) -> str:
    pad = max(0, target_width - _display_width(text))
    if align == "right":
        return (" " * pad) + text
    if align == "center":
        left = pad // 2
        return (" " * left) + text + (" " * (pad - left))
    return text + (" " * pad)


def _truncate_chars(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1].rstrip() + "…"


def _truncate_tail_chars(text: str, limit: int) -> str:
    # Keep the tail of long process panels so recent steps remain visible.
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return "…" + text[-(limit - 1) :].lstrip("\r\n")


def _convert_inline_outside_code(line: str) -> str:
    """Strip unsupported HTML font tags outside inline backtick spans and KOOK tokens."""
    if "<" not in line:
        return line
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "`":
            run = 1
            while i + run < n and line[i + run] == "`":
                run += 1
            pos = i + run
            close_at = -1
            while pos < n:
                if line[pos] == "`":
                    c_run = 1
                    while pos + c_run < n and line[pos + c_run] == "`":
                        c_run += 1
                    if c_run == run:
                        close_at = pos
                        break
                    pos += c_run
                else:
                    pos += 1
            end = (close_at + run) if close_at != -1 else (i + run)
            out.append(line[i:end])
            i = end
            continue
        if ch == "(":
            tok = _KOOK_TOKEN_RE.match(line, i)
            if tok is not None:
                out.append(tok.group(0))
                i = tok.end()
                continue
        if ch == "<":
            tag = _FONT_TAG_RE.match(line, i)
            if tag is not None:
                i = tag.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def markdown_to_kmarkdown(text: str) -> str:
    """Convert GFM prose to KOOK KMarkdown while leaving code fences, code spans, and KOOK tokens intact."""
    if not text:
        return ""
    out: list[str] = []
    fence: tuple[str, int, str] | None = None
    for line in text.split("\n"):
        if fence is not None:
            out.append(line)
            fence = _update_fence(line, fence)
            continue
        next_fence = _update_fence(line, None)
        if next_fence is not None:
            out.append(line)
            fence = next_fence
            continue

        heading = _ATX_HEADING_RE.match(line)
        if heading:
            inner = _convert_inline_outside_code(heading.group(2).strip())
            # KMarkdown has no ATX `#` heading syntax, so render headings as bold lines.
            out.append(inner if _is_fully_bold(inner) else f"**{inner}**")
            continue

        task = _TASK_ITEM_RE.match(line)
        if task:
            indent, mark, body = task.group(1), task.group(2), task.group(3)
            box = "☑" if mark.lower() == "x" else "☐"
            out.append(f"{indent}{box} {_convert_inline_outside_code(body)}")
            continue

        out.append(_convert_inline_outside_code(line))
    return "\n".join(out)


def build_plain_kmarkdown_chunks(text: str, *, max_chars: int = 4500) -> list[str]:
    """Convert *text* to KMarkdown and split into code-fence-safe chunks within *max_chars*."""
    if not text:
        return []
    converted = markdown_to_kmarkdown(text)
    return chunk_markdown(converted, limit=max_chars)


def _dump_card_array(modules: Sequence[dict[str, Any]], *, theme: str, size: str = "lg") -> str:
    payload = [{"type": "card", "theme": theme, "size": size, "modules": list(modules)}]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _header_module(text: str) -> dict[str, Any]:
    return {"type": "header", "text": {"type": "plain-text", "content": _truncate_chars(text, _MAX_HEADER_CHARS)}}


def _kmarkdown_section(text: str) -> dict[str, Any]:
    return {"type": "section", "text": {"type": "kmarkdown", "content": text}}


def _context_kmarkdown(text: str) -> dict[str, Any]:
    return {"type": "context", "elements": [{"type": "kmarkdown", "content": text}]}


def _render_monospace_table_modules(
    headers: list[str],
    aligns: list[str],
    rows: list[list[str]],
    *,
    max_section_chars: int = MAX_KOOK_SECTION_CHARS,
) -> list[dict[str, Any]]:
    col_count = len(headers)
    clean_headers = [_BR_RE.sub(" / ", h.replace("\n", " ")).strip() for h in headers]
    clean_rows = [[_BR_RE.sub(" / ", c.replace("\n", " ")).strip() for c in row] for row in rows]
    widths = [_display_width(clean_headers[idx]) for idx in range(col_count)]
    for row in clean_rows:
        for idx in range(col_count):
            widths[idx] = max(widths[idx], _display_width(row[idx]))

    def _fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(_pad_cell(cells[idx], widths[idx], aligns[idx]) for idx in range(col_count)) + " |"

    header_line = _fmt_row(clean_headers)
    sep_line = "|-" + "-|-".join("-" * max(1, w) for w in widths) + "-|"
    row_lines = [_fmt_row(row) for row in clean_rows]

    fence_overhead = len("```\n\n```")
    max_inner = max(32, max_section_chars - fence_overhead)
    prefix_lines = [header_line, sep_line]
    prefix_text = "\n".join(prefix_lines)

    if len(prefix_text) > max_inner:
        raw_block = "```\n" + "\n".join([prefix_text, *row_lines]) + "\n```"
        return [_kmarkdown_section(chunk) for chunk in chunk_markdown(raw_block, max_section_chars)]

    modules: list[dict[str, Any]] = []
    cur = list(prefix_lines)
    cur_len = len(prefix_text)
    for rline in row_lines:
        add_len = 1 + len(rline)
        if len(cur) > 2 and cur_len + add_len > max_inner:
            modules.append(_kmarkdown_section("```\n" + "\n".join(cur) + "\n```"))
            cur = list(prefix_lines)
            cur_len = len(prefix_text)
        if cur_len + add_len > max_inner:
            for chunk in chunk_markdown("```\n" + "\n".join([*prefix_lines, rline]) + "\n```", max_section_chars):
                modules.append(_kmarkdown_section(chunk))
            cur = list(prefix_lines)
            cur_len = len(prefix_text)
            continue
        cur.append(rline)
        cur_len += add_len
    if len(cur) > 2 or not modules:
        modules.append(_kmarkdown_section("```\n" + "\n".join(cur) + "\n```"))
    return modules


def _render_table_modules(
    headers: list[str],
    aligns: list[str],
    rows: list[list[str]],
    *,
    max_section_chars: int = MAX_KOOK_SECTION_CHARS,
) -> list[dict[str, Any]]:
    col_count = len(headers)
    norm_headers = [markdown_to_kmarkdown(h.strip()) for h in headers]
    norm_rows = [
        [markdown_to_kmarkdown(_BR_RE.sub("\n", cell).strip()) for cell in (row + [""] * col_count)[:col_count]]
        for row in rows
    ]

    oversized = False
    for row in norm_rows:
        row_total = sum(len(c) for c in row)
        if row_total > _MAX_PARAGRAPH_ROW_CHARS or any(len(c) > _MAX_PARAGRAPH_CELL_CHARS for c in row):
            oversized = True
            break
    if any(len(h) > _MAX_PARAGRAPH_CELL_CHARS for h in norm_headers):
        oversized = True

    if col_count not in (2, 3) or oversized:
        return _render_monospace_table_modules(headers, aligns, rows, max_section_chars=max_section_chars)

    header_fields = [
        {"type": "kmarkdown", "content": h if (_is_fully_bold(h) or not h) else f"**{h}**"}
        for h in norm_headers
    ]
    for fld in header_fields:
        if not fld["content"]:
            fld["content"] = "—"
    header_chars = sum(len(f["content"]) for f in header_fields)

    modules: list[dict[str, Any]] = []
    cur_fields = list(header_fields)
    cur_chars = header_chars
    for row in norm_rows:
        row_fields = [{"type": "kmarkdown", "content": c or "—"} for c in row]
        row_chars = sum(len(f["content"]) for f in row_fields)
        if (
            len(cur_fields) > col_count
            and (
                len(cur_fields) + col_count > _MAX_PARAGRAPH_FIELDS
                or cur_chars + row_chars > max_section_chars
            )
        ):
            modules.append({
                "type": "section",
                "text": {"type": "paragraph", "cols": col_count, "fields": cur_fields},
            })
            cur_fields = list(header_fields)
            cur_chars = header_chars
        cur_fields.extend(row_fields)
        cur_chars += row_chars

    modules.append({
        "type": "section",
        "text": {"type": "paragraph", "cols": col_count, "fields": cur_fields},
    })
    return modules


def _format_process_panel_modules(panel: dict[str, Any]) -> list[dict[str, Any]]:
    """Render a Feishu collapsible_panel dict (or plain title/content dict) as compact KOOK modules."""
    title = ""
    header = panel.get("header")
    if isinstance(header, dict):
        title_obj = header.get("title")
        if isinstance(title_obj, dict):
            title = str(title_obj.get("content") or "").strip()
        elif isinstance(title_obj, str):
            title = title_obj.strip()
    if not title:
        title = str(panel.get("title") or panel.get("summary") or "").strip()

    body_parts: list[str] = []
    elements = panel.get("elements")
    if isinstance(elements, list):
        for elem in elements:
            if isinstance(elem, dict) and elem.get("content"):
                body_parts.append(str(elem["content"]))
    if not body_parts:
        for key in ("content", "body", "process_md", "text"):
            val = panel.get(key)
            if isinstance(val, str) and val.strip():
                body_parts.append(val)
                break

    body = markdown_to_kmarkdown("\n\n".join(body_parts).strip())
    if len(body) > _MAX_PROCESS_PANEL_CHARS:
        body = _truncate_tail_chars(body, _MAX_PROCESS_PANEL_CHARS)
    clean_title = markdown_to_kmarkdown(title)

    mods: list[dict[str, Any]] = []
    if clean_title:
        mods.append(_context_kmarkdown(clean_title))
    if body:
        mods.append(_kmarkdown_section(body))
    return mods


def _is_http_url(url: str | None) -> bool:
    return bool(url and str(url).strip().startswith(("http://", "https://")))


def _upload_bytes(
    upload_asset: Callable[[bytes, str], str | None] | None,
    data: bytes,
    filename: str,
) -> str | None:
    if upload_asset is None or not data:
        return None
    try:
        raw = upload_asset(data, filename)
    except Exception as exc:  # noqa: BLE001
        logger.warning("KOOK asset upload failed: %s", type(exc).__name__)
        return None
    clean = str(raw or "").strip()
    return clean if clean else None


def _resolve_attachment_url(
    att: Attachment,
    upload_asset: Callable[[bytes, str], str | None] | None,
    upload_cache: dict[str, str | None],
) -> str | None:
    if _is_http_url(att.url):
        return str(att.url).strip()
    if att.data is not None:
        return _upload_bytes(upload_asset, att.data, att.name or att.kind or "file")
    if att.path:
        path = Path(att.path)
        key = str(path)
        if key in upload_cache:
            return upload_cache[key]
        try:
            data = path.read_bytes() if path.is_file() else b""
        except OSError:
            upload_cache[key] = None
            return None
        url = _upload_bytes(upload_asset, data, att.name or path.name)
        upload_cache[key] = url
        return url
    return None


def _collect_attachment_modules(
    answer_md: str,
    attachments: Sequence[Attachment],
    upload_asset: Callable[[bytes, str], str | None] | None,
    resolve_dirs: Sequence[Path],
) -> list[dict[str, Any]]:
    upload_cache: dict[str, str | None] = {}
    image_urls: list[str] = []
    seen_images: set[str] = set()
    media_modules: list[dict[str, Any]] = []

    def _add_image(url: str | None) -> None:
        if url and url not in seen_images:
            seen_images.add(url)
            image_urls.append(url)

    # Keep resolve_dirs closed when empty so callers must opt in to local markdown image reads.
    if resolve_dirs and upload_asset is not None and answer_md:
        for path in collect_local_image_paths(answer_md, resolve_dirs, max_images=_MAX_LOCAL_IMAGES):
            key = str(path)
            if key not in upload_cache:
                try:
                    data = path.read_bytes()
                except OSError:
                    upload_cache[key] = None
                    continue
                upload_cache[key] = _upload_bytes(upload_asset, data, path.name)
            _add_image(upload_cache[key])

    for att in attachments:
        kind = str(att.kind or "file").strip().lower()
        url = _resolve_attachment_url(att, upload_asset, upload_cache)
        if not url:
            continue
        if kind == "image":
            _add_image(url)
        else:
            mod_type = kind if kind in ("file", "audio", "video") else "file"
            title = _truncate_chars(str(att.name or mod_type).strip() or mod_type, 120)
            media_modules.append({"type": mod_type, "title": title, "src": url})

    mods: list[dict[str, Any]] = []
    for start in range(0, len(image_urls), _MAX_IMAGE_GROUP_SIZE):
        group = image_urls[start : start + _MAX_IMAGE_GROUP_SIZE]
        mods.append({"type": "image-group", "elements": [{"type": "image", "src": src} for src in group]})
    mods.extend(media_modules)
    return mods


def _expand_oversized_module(mod: dict[str, Any], *, max_card_chars: int) -> list[dict[str, Any]]:
    """Split a single module if its serialized card JSON alone exceeds *max_card_chars*."""
    if len(_dump_card_array([mod], theme="secondary")) <= max_card_chars:
        return [mod]

    mtype = mod.get("type")
    if mtype == "section" and isinstance(mod.get("text"), dict):
        text_obj = mod["text"]
        if text_obj.get("type") == "kmarkdown":
            content = str(text_obj.get("content") or "")
            # JSON escaping can expand quotes/newlines, so shrink limit iteratively until serialized card fits.
            limit = min(MAX_KOOK_SECTION_CHARS, max(32, max_card_chars - 96))
            for _ in range(8):
                pieces = chunk_markdown(content, limit=limit) or [content[:limit]]
                mods = [_kmarkdown_section(p) for p in pieces]
                if all(len(_dump_card_array([m], theme="secondary")) <= max_card_chars for m in mods):
                    return mods
                if limit <= 32:
                    break
                limit = max(32, limit // 2)
            step = max(1, limit)
            return [_kmarkdown_section(content[i : i + step]) for i in range(0, len(content), step)]

        if text_obj.get("type") == "paragraph":
            cols = int(text_obj.get("cols") or 2)
            fields = list(text_obj.get("fields") or [])
            if len(fields) > cols * 2:
                header = fields[:cols]
                body_rows = [fields[i : i + cols] for i in range(cols, len(fields), cols)]
                out: list[dict[str, Any]] = []
                cur = list(header)
                for row in body_rows:
                    trial = {
                        "type": "section",
                        "text": {"type": "paragraph", "cols": cols, "fields": cur + row},
                    }
                    if len(cur) > cols and len(_dump_card_array([trial], theme="secondary")) > max_card_chars:
                        out.append({
                            "type": "section",
                            "text": {"type": "paragraph", "cols": cols, "fields": cur},
                        })
                        cur = list(header) + row
                    else:
                        cur.extend(row)
                out.append({"type": "section", "text": {"type": "paragraph", "cols": cols, "fields": cur}})
                if all(len(_dump_card_array([m], theme="secondary")) <= max_card_chars for m in out):
                    return out
            # Fall back to chunked KMarkdown text if even a single table row exceeds max_card_chars.
            lines: list[str] = []
            for i in range(0, len(fields), cols):
                row_txt = " | ".join(str(f.get("content") or "") for f in fields[i : i + cols])
                lines.append(row_txt)
            return _expand_oversized_module(_kmarkdown_section("\n".join(lines)), max_card_chars=max_card_chars)

    if mtype == "image-group":
        elems = list(mod.get("elements") or [])
        if len(elems) > 1:
            out_groups: list[dict[str, Any]] = []
            cur_elems: list[dict[str, Any]] = []
            for el in elems:
                trial = {"type": "image-group", "elements": cur_elems + [el]}
                if cur_elems and len(_dump_card_array([trial], theme="secondary")) > max_card_chars:
                    out_groups.append({"type": "image-group", "elements": cur_elems})
                    cur_elems = [el]
                else:
                    cur_elems.append(el)
            if cur_elems:
                out_groups.append({"type": "image-group", "elements": cur_elems})
            return out_groups

    if mtype == "context":
        elems = list(mod.get("elements") or [])
        if elems and isinstance(elems[0], dict) and elems[0].get("type") == "kmarkdown":
            expanded = _expand_oversized_module(
                _kmarkdown_section(str(elems[0].get("content") or "")),
                max_card_chars=max_card_chars,
            )
            return [
                _context_kmarkdown(str(m["text"]["content"]))
                if len(_dump_card_array([_context_kmarkdown(str(m["text"]["content"]))], theme="secondary"))
                <= max_card_chars
                else m
                for m in expanded
            ]

    return [mod]


def _pack_modules_into_cards(modules: Sequence[dict[str, Any]], *, max_card_chars: int) -> list[str]:
    expanded: list[dict[str, Any]] = []
    for mod in modules:
        expanded.extend(_expand_oversized_module(mod, max_card_chars=max_card_chars))

    cards: list[str] = []
    cur: list[dict[str, Any]] = []

    def _flush() -> None:
        while cur and cur[0].get("type") == "divider":
            cur.pop(0)
        while cur and cur[-1].get("type") == "divider":
            cur.pop()
        if cur:
            cards.append(_dump_card_array(cur, theme="secondary"))
            cur.clear()

    for mod in expanded:
        if mod.get("type") == "divider" and (not cur or cur[-1].get("type") == "divider"):
            continue
        if cur and (
            len(cur) + 1 > MAX_KOOK_MODULES
            or len(_dump_card_array([*cur, mod], theme="secondary")) > max_card_chars
        ):
            _flush()
            if mod.get("type") == "divider":
                continue
        cur.append(mod)
    _flush()

    if not cards:
        cards.append(_dump_card_array([_kmarkdown_section("\u200b")], theme="secondary"))
    return cards


def build_kook_reply_cards(
    answer_md: str,
    *,
    subject: str = "",
    process_panel: dict[str, Any] | None = None,
    footer_text: str = "",
    attachments: Sequence[Attachment] = (),
    upload_asset: Callable[[bytes, str], str | None] | None = None,
    resolve_dirs: Sequence[Path] = (),
    max_card_chars: int = MAX_KOOK_CARD_CHARS,
) -> list[str]:
    """Build one or more KOOK CardMessage JSON array strings obeying KOOK module and length limits."""
    eff_max_chars = max(128, int(max_card_chars))
    eff_section_max = min(MAX_KOOK_SECTION_CHARS, max(64, eff_max_chars - 96))
    modules: list[dict[str, Any]] = []

    clean_subject = (subject or "").strip()
    if clean_subject:
        modules.append(_header_module(clean_subject))

    if isinstance(process_panel, dict) and process_panel:
        panel_mods = _format_process_panel_modules(process_panel)
        if panel_mods:
            modules.extend(panel_mods)
            modules.append({"type": "divider"})

    text = answer_md or ""
    lines = text.split("\n")
    prose_buf: list[str] = []
    fence: tuple[str, int, str] | None = None

    def _flush_prose() -> None:
        if not prose_buf:
            return
        raw = "\n".join(prose_buf).strip("\n")
        prose_buf.clear()
        if not raw.strip():
            return
        converted = markdown_to_kmarkdown(raw)
        for chunk in chunk_markdown(converted, limit=eff_section_max):
            if chunk.strip():
                modules.append(_kmarkdown_section(chunk))

    i = 0
    total = len(lines)
    while i < total:
        line = lines[i]
        if fence is not None:
            prose_buf.append(line)
            fence = _update_fence(line, fence)
            i += 1
            continue
        next_fence = _update_fence(line, None)
        if next_fence is not None:
            prose_buf.append(line)
            fence = next_fence
            i += 1
            continue

        table = detect_table_end(lines, i)
        if table is not None:
            headers, aligns, end = table
            _flush_prose()
            rows = [
                (split_table_row(lines[r]) or []) + [""] * len(headers)
                for r in range(i + 2, end)
            ]
            norm_rows = [r[: len(headers)] for r in rows]
            modules.extend(_render_table_modules(headers, aligns, norm_rows, max_section_chars=eff_section_max))
            i = end
            continue

        if _HR_RE.match(line):
            _flush_prose()
            modules.append({"type": "divider"})
            i += 1
            continue

        prose_buf.append(line)
        i += 1
    _flush_prose()

    modules.extend(_collect_attachment_modules(text, attachments, upload_asset, resolve_dirs))

    clean_footer = markdown_to_kmarkdown((footer_text or "").strip())
    if clean_footer:
        modules.append(_context_kmarkdown(clean_footer))

    return _pack_modules_into_cards(modules, max_card_chars=eff_max_chars)


def _extract_text_obj(obj: Any) -> str:
    if isinstance(obj, str):
        return obj.strip()
    if not isinstance(obj, dict):
        return ""
    if obj.get("type") == "paragraph":
        cols = obj.get("cols")
        fields = obj.get("fields")
        if not isinstance(fields, list):
            return ""
        items = [_extract_text_obj(f) for f in fields]
        if isinstance(cols, int) and cols > 0:
            rows = [
                " | ".join(p for p in items[idx : idx + cols] if p)
                for idx in range(0, len(items), cols)
            ]
            return "\n".join(r for r in rows if r)
        return " | ".join(p for p in items if p)
    content = obj.get("content")
    return content.strip() if isinstance(content, str) else ""


def extract_card_text(raw_content: str) -> str:
    """Safely extract readable text from an inbound KOOK type=10 CardMessage JSON string."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        return ""
    try:
        parsed = json.loads(raw_content)
    except (ValueError, TypeError):
        return ""

    if isinstance(parsed, dict):
        cards: list[Any] = [parsed]
    elif isinstance(parsed, list):
        cards = parsed
    else:
        return ""

    parts: list[str] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        modules = card.get("modules")
        if not isinstance(modules, list):
            continue
        for mod in modules:
            if not isinstance(mod, dict):
                continue
            mtype = mod.get("type")
            if mtype == "header":
                txt = _extract_text_obj(mod.get("text"))
                if txt:
                    parts.append(txt)
            elif mtype == "section":
                txt = _extract_text_obj(mod.get("text"))
                if txt:
                    parts.append(txt)
            elif mtype == "context":
                elems = mod.get("elements")
                if isinstance(elems, list):
                    ctx_items: list[str] = []
                    for el in elems:
                        if isinstance(el, dict) and el.get("type") == "image":
                            alt = str(el.get("alt") or "").strip()
                            ctx_items.append(f"[image: {alt}]" if alt else "[image]")
                        else:
                            txt = _extract_text_obj(el)
                            if txt:
                                ctx_items.append(txt)
                    if ctx_items:
                        parts.append(" ".join(ctx_items))
            elif mtype in ("file", "audio", "video"):
                title = str(mod.get("title") or "").strip()
                parts.append(f"[{mtype}: {title}]" if title else f"[{mtype}]")
            elif mtype in ("image-group", "container"):
                elems = mod.get("elements")
                if isinstance(elems, list) and elems:
                    labels = []
                    for el in elems:
                        if isinstance(el, dict):
                            alt = str(el.get("alt") or "").strip()
                            labels.append(f"[image: {alt}]" if alt else "[image]")
                    if labels:
                        parts.append(" ".join(labels))
            elif mtype == "action-group":
                elems = mod.get("elements")
                if isinstance(elems, list):
                    btn_labels = [
                        _extract_text_obj(el.get("text"))
                        for el in elems
                        if isinstance(el, dict) and el.get("type") == "button"
                    ]
                    btn_labels = [lbl for lbl in btn_labels if lbl]
                    if btn_labels:
                        parts.append(" / ".join(btn_labels))
            elif mtype == "invite":
                code = str(mod.get("code") or "").strip()
                if code:
                    parts.append(f"[invite: {code}]")
    return "\n".join(parts).strip()


__all__ = [
    "MAX_KOOK_CARD_CHARS",
    "MAX_KOOK_MODULES",
    "MAX_KOOK_SECTION_CHARS",
    "build_kook_reply_cards",
    "build_plain_kmarkdown_chunks",
    "extract_card_text",
    "markdown_to_kmarkdown",
]
