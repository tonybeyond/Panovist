"""mdlite: a safe converter for a restricted Markdown subset."""

import html
import re

_URL_STOP = frozenset({'<', '>', '"', '`'})


def render(markdown: str) -> str:
    """Convert restricted Markdown to safe HTML."""
    if not markdown or not markdown.strip():
        return ""

    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    blocks: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        if _is_blank(line):
            i += 1
            continue

        heading = _parse_heading(line)
        if heading is not None:
            tag, content = heading
            blocks.append(f"<{tag}>{_render_inline(content)}</{tag}>")
            i += 1
            continue

        if line.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            escaped_code = html.escape("\n".join(code_lines), quote=True)
            blocks.append("<pre><code>" + escaped_code + "</code></pre>")
            continue

        if _is_hr(line):
            blocks.append("<hr>")
            i += 1
            continue

        if "|" in line and i + 1 < n and _is_table_separator(lines[i + 1]):
            header_cells = _split_table_row(line)
            i += 2
            body_rows: list[list[str]] = []
            while i < n and "|" in lines[i]:
                body_rows.append(_split_table_row(lines[i]))
                i += 1
            blocks.append(_build_table(header_cells, body_rows))
            continue

        item = _match_list_item(line, 3)
        if item is not None:
            kind, _ = item
            items: list[str] = []
            while i < n and not _is_blank(lines[i]):
                current = _match_list_item(lines[i], None)
                if current is None or current[0] != kind:
                    break
                items.append(_render_inline(current[1]))
                i += 1
            tag = "ul" if kind == "ul" else "ol"
            body = "".join(f"<li>{entry}</li>" for entry in items)
            blocks.append(f"<{tag}>{body}</{tag}>")
            continue

        if _is_blockquote(line):
            quote_parts: list[str] = []
            while i < n and not _is_blank(lines[i]):
                content = _blockquote_content(lines[i])
                if content is None:
                    break
                quote_parts.append(content.strip())
                i += 1
            blocks.append(
                "<blockquote><p>"
                + _render_inline(" ".join(quote_parts))
                + "</p></blockquote>"
            )
            continue

        para_lines: list[str] = []
        while i < n and not _is_blank(lines[i]):
            if para_lines and _starts_block(lines, i):
                break
            para_lines.append(lines[i].strip())
            i += 1

        if para_lines:
            blocks.append("<p>" + _render_inline(" ".join(para_lines)) + "</p>")
        else:
            i += 1

    return "\n".join(blocks)


def _is_blank(line: str) -> bool:
    """Return True for a blank or whitespace-only line."""
    return line.strip() == ""


def _parse_heading(line: str) -> tuple[str, str] | None:
    """Parse an ATX heading and map its level to h2, h3, or h4."""
    count = 0
    while count < len(line) and count < 7 and line[count] == "#":
        count += 1

    if 1 <= count <= 6 and count < len(line) and line[count] == " ":
        content = line[count + 1:].strip()
        if count == 1:
            tag = "h2"
        elif count == 2:
            tag = "h3"
        else:
            tag = "h4"
        return tag, content

    return None


def _is_hr(line: str) -> bool:
    """Return True for a horizontal rule line."""
    compact = line.strip().replace(" ", "")
    if len(compact) < 3:
        return False
    marker = compact[0]
    if marker not in "-*_":
        return False
    return all(ch == marker for ch in compact)


def _is_table_separator(line: str) -> bool:
    """Return True for a GitHub-style table separator line."""
    stripped = line.strip()
    if "-" not in stripped:
        return False
    return all(ch in "|-: " for ch in stripped)


def _split_table_row(line: str) -> list[str]:
    """Split a table row on pipes and strip outer empty cells."""
    cells = line.split("|")
    if cells and cells[0].strip() == "":
        cells = cells[1:]
    if cells and cells[-1].strip() == "":
        cells = cells[:-1]
    return [cell.strip() for cell in cells]


def _build_table(header_cells: list[str], body_rows: list[list[str]]) -> str:
    """Build a safe HTML table from header and body cells."""
    columns = len(header_cells)
    parts: list[str] = ["<table><thead><tr>"]
    for cell in header_cells:
        parts.append("<th>" + _render_inline(cell) + "</th>")
    parts.append("</tr></thead>")

    if body_rows:
        parts.append("<tbody>")
        for row in body_rows:
            if len(row) < columns:
                row = row + [""] * (columns - len(row))
            else:
                row = row[:columns]
            parts.append("<tr>")
            for cell in row:
                parts.append("<td>" + _render_inline(cell) + "</td>")
            parts.append("</tr>")
        parts.append("</tbody>")

    parts.append("</table>")
    return "".join(parts)


def _match_list_item(line: str, max_indent: int | None) -> tuple[str, str] | None:
    """Match an unordered or ordered list item."""
    stripped = line.lstrip(" ")
    indent = len(line) - len(stripped)
    if max_indent is not None and indent > max_indent:
        return None

    if len(stripped) >= 2 and stripped[0] in "-*+" and stripped[1] == " ":
        return "ul", stripped[2:].strip()

    digits = 0
    while digits < len(stripped) and stripped[digits].isdigit():
        digits += 1

    if (
        digits > 0
        and digits + 1 < len(stripped)
        and stripped[digits] in ".)"
        and stripped[digits + 1] == " "
    ):
        return "ol", stripped[digits + 2:].strip()

    return None


def _blockquote_content(line: str) -> str | None:
    """Return blockquote content for a line, or None if not a quote line."""
    stripped = line.lstrip(" ")
    indent = len(line) - len(stripped)
    if indent <= 3 and stripped.startswith(">"):
        content = stripped[1:]
        if content.startswith(" "):
            content = content[1:]
        return content
    return None


def _is_blockquote(line: str) -> bool:
    """Return True if the line starts a blockquote."""
    return _blockquote_content(line) is not None


def _starts_block(lines: list[str], index: int) -> bool:
    """Return True if the line starts a block that ends a paragraph."""
    line = lines[index]

    if _parse_heading(line) is not None:
        return True
    if line.startswith("```"):
        return True
    if _is_hr(line):
        return True
    if _match_list_item(line, 3) is not None:
        return True
    if _is_blockquote(line):
        return True
    if "|" in line and index + 1 < len(lines) and _is_table_separator(lines[index + 1]):
        return True
    return False


def _render_inline(
    text: str,
    allow_links: bool = True,
    allow_bare: bool = True,
    allow_code: bool = True,
) -> str:
    """Render inline Markdown to safe HTML."""
    tokens = _tokenize_inline(text, allow_links, allow_bare, allow_code)
    return _render_tokens(tokens)


_CITATION = re.compile(r"\[\[(\d{1,4})\]\]\(")


def _tokenize_inline(
    text: str,
    allow_links: bool,
    allow_bare: bool,
    allow_code: bool,
) -> list[tuple[str, str]]:
    """Tokenize inline Markdown into text and already-safe HTML fragments."""
    tokens: list[tuple[str, str]] = []
    buffer: list[str] = []
    length = len(text)
    i = 0

    def flush() -> None:
        if buffer:
            tokens.append(("text", "".join(buffer)))
            buffer.clear()

    while i < length:
        char = text[i]

        if allow_code and char == "`":
            end = text.find("`", i + 1)
            if end != -1:
                flush()
                content = html.escape(text[i + 1:end], quote=True)
                tokens.append(("html", "<code>" + content + "</code>"))
                i = end + 1
                continue
            buffer.append(char)
            i += 1
            continue

        cite = _CITATION.match(text, i) if allow_links and char == "[" else None
        if cite:
            # Research reports cite as "[[12]](url)": a link whose text is the bracketed number.
            close_paren = _find_closing_paren(text, cite.end())
            if close_paren != -1:
                flush()
                url = text[cite.end():close_paren].strip()
                mark = f"[{cite.group(1)}]"
                if _is_safe_url(url):
                    escaped_url = html.escape(url, quote=True)
                    mark = f'<a href="{escaped_url}" rel="noopener noreferrer" target="_blank">{mark}</a>'
                tokens.append(("html", mark))
                i = close_paren + 1
                continue

        if allow_links and char == "[":
            # The link text ends at the first "]" and may not contain "[": this keeps
            # footnote marks such as "[1]" literal when a real link follows later.
            close_start = text.find("]", i + 1)
            if close_start == -1:
                allow_links = False
                buffer.append(char)
                i += 1
                continue
            if not text.startswith("(", close_start + 1) or text.find("[", i + 1, close_start) != -1:
                buffer.append(char)
                i += 1
                continue

            close_paren = _find_closing_paren(text, close_start + 2)
            if close_paren == -1:
                allow_links = False
                buffer.append(char)
                i += 1
                continue

            link_text = text[i + 1:close_start]
            url_raw = text[close_start + 2:close_paren]
            flush()

            url = url_raw.strip()
            rendered_text = _render_inline(
                link_text,
                allow_links=False,
                allow_bare=False,
                allow_code=False,
            )

            if _is_safe_url(url):
                escaped_url = html.escape(url, quote=True)
                tokens.append(
                    (
                        "html",
                        f'<a href="{escaped_url}" '
                        f'rel="noopener noreferrer" target="_blank">'
                        f"{rendered_text}</a>",
                    )
                )
            else:
                tokens.append(("html", rendered_text))

            i = close_paren + 1
            continue

        if allow_bare and (char == "h" or char == "H") and _url_at(text, i):
            end = i
            while end < length and not _is_url_stop(text[end]):
                end += 1

            trimmed = end
            while trimmed > i and text[trimmed - 1] in ".,;:!?)":
                trimmed -= 1

            if trimmed > i:
                flush()
                url_text = text[i:trimmed]
                escaped = html.escape(url_text, quote=True)
                tokens.append(
                    (
                        "html",
                        f'<a href="{escaped}" '
                        f'rel="noopener noreferrer" target="_blank">'
                        f"{escaped}</a>",
                    )
                )
                if trimmed < end:
                    buffer.append(text[trimmed:end])
                i = end
                continue

        buffer.append(char)
        i += 1

    flush()
    return tokens


def _find_closing_paren(text: str, start: int) -> int:
    """Find the closing parenthesis of a Markdown link destination."""
    depth = 0
    i = start
    length = len(text)

    while i < length:
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                return i
            depth -= 1
        elif char == "\n":
            return -1
        i += 1

    return -1


def _is_safe_url(url: str) -> bool:
    """Return True if the URL is an allowed absolute HTTP(S) URL."""
    lowered = url.lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        return False

    for char in url:
        if char.isspace() or char in _URL_STOP:
            return False

    return True


def _url_at(text: str, index: int) -> bool:
    """Return True if text at index starts with http:// or https://."""
    return (
        text[index:index + 7].lower() == "http://"
        or text[index:index + 8].lower() == "https://"
    )


def _is_url_stop(char: str) -> bool:
    """Return True if a bare URL must stop at this character."""
    return char.isspace() or char in _URL_STOP


def _render_tokens(tokens: list[tuple[str, str]]) -> str:
    """Render tokenized inline content with simple emphasis processing."""
    atoms: list[tuple[str, str]] = []
    for kind, value in tokens:
        if kind == "text":
            for char in value:
                atoms.append(("char", char))
        else:
            atoms.append(("html", value))

    out: list[list[object]] = []
    i = 0
    length = len(atoms)

    while i < length:
        kind, value = atoms[i]

        if kind == "char" and value in "*_":
            marker_char = value
            end = i
            while (
                end < length
                and atoms[end][0] == "char"
                and atoms[end][1] == marker_char
            ):
                end += 1

            run_length = end - i
            marker_length = 2 if run_length >= 2 else 1
            before = _atom_char(atoms, i - 1)
            after = _atom_char(atoms, end)

            can_open = not after.isspace()
            can_close = not before.isspace()

            if marker_char == "_":
                if before.isalnum():
                    can_open = False
                if after.isalnum():
                    can_close = False

            marker = marker_char * marker_length
            out.append(["delim", marker, None, can_open, can_close])

            if run_length > marker_length:
                out.append(["text", marker_char * (run_length - marker_length)])

            i = end
            continue

        if kind == "html":
            out.append(["html", value])
            i += 1
            continue

        start = i
        i += 1
        while (
            i < length
            and atoms[i][0] == "char"
            and atoms[i][1] not in "*_"
        ):
            i += 1
        out.append(["text", "".join(atoms[k][1] for k in range(start, i))])

    stack: list[int] = []

    for index, token in enumerate(out):
        if token[0] != "delim":
            continue

        marker = token[1]
        can_open = token[3]
        can_close = token[4]

        if can_close and stack:
            opener_index = stack[-1]
            opener = out[opener_index]
            if opener[0] == "delim" and opener[1] == marker:
                stack.pop()
                tag = "strong" if len(marker) == 2 else "em"
                opener[2] = f"<{tag}>"
                token[2] = f"</{tag}>"
                continue

        if can_open:
            stack.append(index)

    parts: list[str] = []

    for token in out:
        kind = token[0]
        if kind == "text":
            parts.append(html.escape(token[1], quote=True))
        elif kind == "html":
            parts.append(token[1])
        else:
            tag = token[2]
            if tag is not None:
                parts.append(tag)
            else:
                parts.append(html.escape(token[1], quote=True))

    return "".join(parts)


def _atom_char(atoms: list[tuple[str, str]], index: int) -> str:
    """Return the character before or after an atom for emphasis flanking."""
    if index < 0 or index >= len(atoms):
        return " "

    kind, value = atoms[index]
    if kind == "char":
        return value
    return "#"
