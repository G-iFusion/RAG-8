from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

from src.config import DOCS_CLEAN_PATH, DOCS_RAW_PATH

# PDF / HTML артефакты
PDF_PAGE_PATTERN = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:/\s*\d+)?\s*$",
    re.IGNORECASE,
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
HTML_ENTITY_PATTERN = re.compile(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);")

# Markdown
MARKDOWN_HEADER_PATTERN = re.compile(r"^#{1,6}\s+")
MARKDOWN_BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
MARKDOWN_ITALIC_PATTERN = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
MARKDOWN_INLINE_CODE_PATTERN = re.compile(r"`([^`]+)`")
MARKDOWN_HR_PATTERN = re.compile(r"^[\-*_]{3,}\s*$")
MARKDOWN_BLOCKQUOTE_PATTERN = re.compile(r"^>\s?")
MARKDOWN_TABLE_ROW_PATTERN = re.compile(r"^\|.+\|$")
MARKDOWN_TABLE_SEP_PATTERN = re.compile(r"^\|[\s\-:|]+\|$")
FENCED_CODE_BLOCK_PATTERN = re.compile(r"```(?:[\w+-]*)?\n?(.*?)```", re.DOTALL)

# Пробелы и переносы
TRAILING_SPACES_PATTERN = re.compile(r"[ \t]+$", re.MULTILINE)
MULTIPLE_BLANK_LINES_PATTERN = re.compile(r"\n{3,}")
ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200d\ufeff]")
SOFT_HYPHEN_PATTERN = re.compile(r"\u00ad")
FORM_FEED_PATTERN = re.compile(r"\f")

# Декоративные символы (эмодзи, маркеры списков-иконки)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "⚠️⚡️"
    "]+",
    flags=re.UNICODE,
)
BULLET_SYMBOLS_PATTERN = re.compile(r"^[ \t]*[•●▪▫◦]\s*", re.MULTILINE)


def _is_table_separator(line: str) -> bool:
    return bool(MARKDOWN_TABLE_SEP_PATTERN.match(line.strip()))


def _table_row_to_text(line: str) -> str:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    cells = [cell for cell in cells if cell]
    if not cells:
        return ""
    if len(cells) == 1:
        return cells[0]
    return " — ".join(cells)


def _unwrap_fenced_code_blocks(text: str) -> str:
    def replace_block(match: re.Match[str]) -> str:
        content = match.group(1).strip("\n")
        return f"\n{content}\n"

    return FENCED_CODE_BLOCK_PATTERN.sub(replace_block, text)


def _normalize_table_lines(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _is_table_separator(stripped):
            continue
        if MARKDOWN_TABLE_ROW_PATTERN.match(stripped):
            converted = _table_row_to_text(stripped)
            if converted:
                lines.append(converted)
            continue
        lines.append(line)
    return "\n".join(lines)


def _strip_control_characters(text: str) -> str:
    cleaned: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category in {"Cc", "Cf"} and char not in "\n\t":
            continue
        cleaned.append(char)
    return "".join(cleaned)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = FORM_FEED_PATTERN.sub("\n", text)
    text = SOFT_HYPHEN_PATTERN.sub("", text)
    text = ZERO_WIDTH_PATTERN.sub("", text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = HTML_ENTITY_PATTERN.sub(lambda m: html.unescape(m.group(0)), text)
    text = html.unescape(text)
    text = _unwrap_fenced_code_blocks(text)
    text = _normalize_table_lines(text)

    processed_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if PDF_PAGE_PATTERN.match(stripped):
            continue

        line = MARKDOWN_BLOCKQUOTE_PATTERN.sub("", line)
        line = MARKDOWN_HEADER_PATTERN.sub("", line)
        line = MARKDOWN_BOLD_PATTERN.sub(r"\1", line)
        line = MARKDOWN_ITALIC_PATTERN.sub(r"\1", line)
        line = MARKDOWN_INLINE_CODE_PATTERN.sub(r"\1", line)
        line = EMOJI_PATTERN.sub("", line)
        line = BULLET_SYMBOLS_PATTERN.sub("- ", line)

        if MARKDOWN_HR_PATTERN.match(stripped):
            processed_lines.append("")
            continue

        processed_lines.append(line.strip())

    text = "\n".join(processed_lines)
    text = TRAILING_SPACES_PATTERN.sub("", text)
    text = MULTIPLE_BLANK_LINES_PATTERN.sub("\n\n", text)
    text = _strip_control_characters(text)
    return text.strip() + "\n"


def preprocess_docs(
    input_path: Path = DOCS_RAW_PATH,
    output_path: Path = DOCS_CLEAN_PATH,
) -> dict[str, int]:
    raw = input_path.read_text(encoding="utf-8")
    cleaned = clean_text(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned, encoding="utf-8")

    return {
        "input_chars": len(raw),
        "output_chars": len(cleaned),
        "input_lines": raw.count("\n") + 1,
        "output_lines": cleaned.count("\n") + 1,
    }
