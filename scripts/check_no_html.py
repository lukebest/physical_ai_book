#!/usr/bin/env python3
"""Reject raw HTML tags inside manuscripts/*.md.

Fenced code blocks (``` / ~~~) and inline code spans (`...`) are ignored so
technical snippets, CLI examples, and math comparisons do not trigger false
positives. Comments like <!-- ... --> are also rejected as raw HTML.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPTS_DIR = ROOT / "manuscripts"

# Matches HTML opening/closing/self-closing tags or comments.
# Avoids matching mathematical inequalities like `x < y` or autolinks `<https://...>`.
HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
HTML_TAG_RE = re.compile(
    r"</?(?:a|abbr|aside|b|br|button|center|code|details|div|em|figure|figcaption|"
    r"font|footer|h[1-6]|header|hr|i|iframe|img|input|kbd|li|main|nav|ol|p|pre|"
    r"section|small|span|strong|sub|summary|sup|svg|table|tbody|td|tfoot|th|thead|"
    r"tr|u|ul|video|audio|source|script|style)(?:\s[^>]*)?/?>",
    re.IGNORECASE,
)


def strip_inline_code(line: str) -> str:
    """Remove inline backtick spans of arbitrary length from a single line."""
    return re.sub(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)", "", line)


def scan_file(path: Path) -> list[tuple[int, str, str]]:
    """Return list of (line_no, match_text, line_preview) violations."""
    violations: list[tuple[int, str, str]] = []
    text = path.read_text(encoding="utf-8")

    in_fence = False
    fence_marker = ""
    fence_len = 0

    for idx, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.lstrip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            char, length = marker[0], len(marker)
            if not in_fence:
                in_fence = True
                fence_marker = char
                fence_len = length
                continue
            if char == fence_marker and length >= fence_len:
                in_fence = False
                fence_marker = ""
                fence_len = 0
                continue

        if in_fence:
            continue

        cleaned = strip_inline_code(raw_line)
        for pattern in (HTML_COMMENT_RE, HTML_TAG_RE):
            for m in pattern.finditer(cleaned):
                preview = raw_line.strip()
                if len(preview) > 100:
                    preview = preview[:97] + "..."
                violations.append((idx, m.group(0), preview))

    return violations


def main() -> int:
    if not MANUSCRIPTS_DIR.exists():
        print(f"ERROR: directory not found: {MANUSCRIPTS_DIR}", file=sys.stderr)
        return 2

    md_files = sorted(MANUSCRIPTS_DIR.glob("*.md"))
    if not md_files:
        print(f"ERROR: no Markdown files found in {MANUSCRIPTS_DIR}", file=sys.stderr)
        return 2

    total_violations = 0
    for md_file in md_files:
        violations = scan_file(md_file)
        if violations:
            rel = md_file.relative_to(ROOT)
            for line_no, tag, preview in violations:
                print(f"{rel}:{line_no}: raw HTML disallowed ({tag!r}) -> {preview}")
                total_violations += 1

    if total_violations:
        print(f"\nFAILED: found {total_violations} raw HTML violation(s).", file=sys.stderr)
        return 1

    print(f"OK: checked {len(md_files)} manuscript file(s), 0 raw HTML violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
