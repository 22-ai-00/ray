"""Tests for KOOK CardMessage JSON and KMarkdown builders."""
from __future__ import annotations

import json
from pathlib import Path

from freehand.gateway.feishu_card import build_collapsible_process_panel
from freehand.gateway.kook_card import (
    MAX_KOOK_CARD_CHARS,
    MAX_KOOK_MODULES,
    MAX_KOOK_SECTION_CHARS,
    build_kook_reply_cards,
    build_plain_kmarkdown_chunks,
    extract_card_text,
    markdown_to_kmarkdown,
)
from freehand.gateway.types import Attachment

_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00"
    b"\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _parse_single_card(raw: str) -> dict:
    payload = json.loads(raw)
    assert isinstance(payload, list) and len(payload) == 1
    assert payload[0]["type"] == "card"
    return payload[0]


def test_markdown_to_kmarkdown_preserves_code_and_kook_tokens() -> None:
    md = "\n".join([
        "# Title One",
        "## **Already Bold**",
        "### **Part A** and **Part B**",
        "- [ ] pending task",
        "- [x] done task",
        "Keep **bold** *italic* ~~strike~~ [link](https://example.com) (met)12345(met) (chn)67890(chn).",
        "Strip <font color='grey'>status</font> but keep `<font color='red'>inline</font>`.",
        "```python",
        "# not a heading",
        "- [ ] not a task",
        "print('<font>ok</font>')",
        "```",
        "> quote stays",
        "1. ordered item",
    ])
    got = markdown_to_kmarkdown(md)
    lines = got.split("\n")
    assert lines[0] == "**Title One**"
    assert lines[1] == "**Already Bold**"
    assert lines[2] == "****Part A** and **Part B****"
    assert lines[3] == "☐ pending task"
    assert lines[4] == "☑ done task"
    assert "(met)12345(met)" in lines[5]
    assert "(chn)67890(chn)" in lines[5]
    assert "**bold** *italic* ~~strike~~ [link](https://example.com)" in lines[5]
    assert lines[6] == "Strip status but keep `<font color='red'>inline</font>`."
    assert "# not a heading" in got
    assert "- [ ] not a task" in got
    assert "print('<font>ok</font>')" in got
    assert "> quote stays" in got
    assert "1. ordered item" in got


def test_build_plain_kmarkdown_chunks_splits_with_code_fences() -> None:
    code = "```bash\n" + "\n".join(f"echo line_{i}" for i in range(40)) + "\n```"
    chunks = build_plain_kmarkdown_chunks("# Header\n\n" + code, max_chars=120)
    assert len(chunks) >= 2
    assert all(len(c) <= 120 for c in chunks)
    assert chunks[0].startswith("**Header**")
    for chunk in chunks:
        assert chunk.count("```") % 2 == 0


def test_pipe_table_two_and_three_cols_use_paragraph_module() -> None:
    md = "\n".join([
        "| Name | Score | Status |",
        "| :--- | :---: | ---: |",
        "| Alice | 98 | OK |",
        "| Bob | 87 | |",
    ])
    cards = build_kook_reply_cards(md)
    assert len(cards) == 1
    card = _parse_single_card(cards[0])
    section = card["modules"][0]
    assert section["type"] == "section"
    assert section["text"]["type"] == "paragraph"
    assert section["text"]["cols"] == 3
    contents = [f["content"] for f in section["text"]["fields"]]
    assert contents == ["**Name**", "**Score**", "**Status**", "Alice", "98", "OK", "Bob", "87", "—"]


def test_pipe_table_four_cols_and_oversized_row_use_monospace_block() -> None:
    wide_md = "\n".join([
        "| A | B | C | D |",
        "| - | - | - | - |",
        "| 1 | 2 | 3 | 4 |",
        "| 中文 | x | y | z |",
    ])
    wide_card = _parse_single_card(build_kook_reply_cards(wide_md)[0])
    wide_text = wide_card["modules"][0]["text"]["content"]
    assert wide_card["modules"][0]["text"]["type"] == "kmarkdown"
    assert wide_text.startswith("```\n") and wide_text.endswith("\n```")
    assert "| 中文 |" in wide_text

    long_val = "x" * 220
    oversized_md = f"| Key | Value |\n| --- | --- |\n| k | {long_val} |"
    over_card = _parse_single_card(build_kook_reply_cards(oversized_md)[0])
    assert over_card["modules"][0]["text"]["type"] == "kmarkdown"
    assert over_card["modules"][0]["text"]["content"].startswith("```\n")


def test_pipe_table_inside_code_fence_is_not_parsed_as_table() -> None:
    md = "```md\n| A | B |\n| - | - |\n| 1 | 2 |\n```"
    card = _parse_single_card(build_kook_reply_cards(md)[0])
    assert len(card["modules"]) == 1
    assert card["modules"][0]["text"]["type"] == "kmarkdown"
    assert card["modules"][0]["text"]["content"] == md


def test_local_images_and_attachment_modules_with_group_cap(tmp_path: Path) -> None:
    img_paths: list[Path] = []
    for idx in range(11):
        p = tmp_path / f"img_{idx}.png"
        p.write_bytes(_PNG_1X1)
        img_paths.append(p)

    uploaded: list[str] = []

    def fake_upload(data: bytes, filename: str) -> str | None:
        assert data == _PNG_1X1 or data in (b"pdf-data", b"mp3-data", b"mp4-data")
        uploaded.append(filename)
        if filename == "fail.bin":
            return None
        return f"https://img.kookapp.cn/assets/{filename}"

    md = "\n".join(f"![pic{i}]({p})" for i, p in enumerate(img_paths))
    attachments = [
        Attachment(kind="file", name="doc.pdf", data=b"pdf-data"),
        Attachment(kind="audio", name="voice.mp3", url="https://img.kookapp.cn/assets/voice.mp3"),
        Attachment(kind="video", name="clip.mp4", data=b"mp4-data"),
        Attachment(kind="file", name="fail.bin", data=b"pdf-data"),
    ]
    cards = build_kook_reply_cards(
        md,
        attachments=attachments,
        upload_asset=fake_upload,
        resolve_dirs=(tmp_path,),
    )
    card = _parse_single_card(cards[0])
    groups = [m for m in card["modules"] if m["type"] == "image-group"]
    assert [len(g["elements"]) for g in groups] == [9, 2]
    assert all(el["type"] == "image" for g in groups for el in g["elements"])

    media = {m["type"]: m for m in card["modules"] if m["type"] in ("file", "audio", "video")}
    assert media["file"]["title"] == "doc.pdf"
    assert media["file"]["src"] == "https://img.kookapp.cn/assets/doc.pdf"
    assert media["audio"]["src"] == "https://img.kookapp.cn/assets/voice.mp3"
    assert media["video"]["title"] == "clip.mp4"
    assert "fail.bin" in uploaded

    # Empty resolve_dirs keeps local markdown image reading closed.
    closed_cards = build_kook_reply_cards(md, upload_asset=fake_upload, resolve_dirs=())
    closed_card = _parse_single_card(closed_cards[0])
    assert not any(m["type"] == "image-group" for m in closed_card["modules"])


def test_reply_cards_include_subject_process_panel_footer_and_enforce_limits() -> None:
    panel = build_collapsible_process_panel(
        steps=[{"name": "bash", "status": "done", "summary": "pytest"}],
        reasoning_text="Checking test suite",
        elapsed_s=2.5,
        lang="en",
    )
    # Force both module-count and character-length chunking.
    blocks = [f"Section {i}\n\n---\n\n" + ("word " * 120) for i in range(60)]
    md = "\n\n".join(blocks)
    cards = build_kook_reply_cards(
        md,
        subject="Weekly Report",
        process_panel=panel,
        footer_text="<font color='grey'>Completed · 2.5s</font>",
    )
    assert len(cards) > 1
    first = _parse_single_card(cards[0])
    assert first["modules"][0]["type"] == "header"
    assert first["modules"][0]["text"]["content"] == "Weekly Report"
    assert first["modules"][1]["type"] == "context"
    assert "Thought & steps" in first["modules"][1]["elements"][0]["content"]

    last = _parse_single_card(cards[-1])
    assert last["modules"][-1]["type"] == "context"
    assert last["modules"][-1]["elements"][0]["content"] == "Completed · 2.5s"

    for raw in cards:
        assert len(raw) <= MAX_KOOK_CARD_CHARS
        card = _parse_single_card(raw)
        assert len(card["modules"]) <= MAX_KOOK_MODULES
        for mod in card["modules"]:
            if mod["type"] == "section" and mod["text"]["type"] == "kmarkdown":
                assert len(mod["text"]["content"]) <= MAX_KOOK_SECTION_CHARS

    # Tight custom max_card_chars splits oversized single section strictly under budget.
    tight_cards = build_kook_reply_cards('"quoted"\n' * 150, max_card_chars=400)
    assert len(tight_cards) > 1
    for raw in tight_cards:
        assert len(raw) <= 400
        _parse_single_card(raw)


def test_extract_card_text_valid_and_malformed() -> None:
    card = [
        {
            "type": "card",
            "modules": [
                {"type": "header", "text": {"type": "plain-text", "content": "Deploy Notice"}},
                {"type": "section", "text": {"type": "kmarkdown", "content": "Build **green**"}},
                {
                    "type": "section",
                    "text": {
                        "type": "paragraph",
                        "cols": 2,
                        "fields": [
                            {"type": "kmarkdown", "content": "Env"},
                            {"type": "kmarkdown", "content": "Prod"},
                            {"type": "kmarkdown", "content": "Tag"},
                            {"type": "kmarkdown", "content": "v1.0"},
                        ],
                    },
                },
                {"type": "context", "elements": [{"type": "plain-text", "content": "just now"}]},
                {"type": "file", "title": "notes.txt", "src": "https://img.kookapp.cn/a"},
                {"type": "image-group", "elements": [{"type": "image", "src": "https://img.kookapp.cn/b"}]},
            ],
        }
    ]
    extracted = extract_card_text(json.dumps(card))
    assert "Deploy Notice" in extracted
    assert "Build **green**" in extracted
    assert "Env | Prod" in extracted
    assert "Tag | v1.0" in extracted
    assert "just now" in extracted
    assert "[file: notes.txt]" in extracted
    assert "[image]" in extracted

    assert extract_card_text("") == ""
    assert extract_card_text("{not json") == ""
    assert extract_card_text("42") == ""
    assert extract_card_text(json.dumps([None, {"modules": "bad"}])) == ""
