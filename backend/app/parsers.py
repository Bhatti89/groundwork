"""Turn uploaded files into a flat list of sections.

Every section keeps where it came from (heading path and page number), which
is what lets an answer cite "Travel & Expense Policy, 5. Hotels, p. 2".
Supported: PDF, DOCX, Markdown, plain text.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

from pypdf import PdfReader


@dataclass
class Section:
    heading: str          # "Travel & Expense Policy > 5. Hotels"
    text: str
    page: int | None = None


@dataclass
class ParsedDoc:
    title: str
    meta: dict = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)
    pages: int | None = None


FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.S)
HEAD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _front_matter(text: str) -> tuple[dict, str]:
    m = FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def parse_markdown(text: str, fallback_title: str) -> ParsedDoc:
    meta, body = _front_matter(text)
    title = meta.get("title", fallback_title)
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []

    def flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            path = " > ".join(h for _, h in stack) or title
            sections.append(Section(heading=path, text=content))
        buf.clear()

    for line in body.splitlines():
        m = HEAD.match(line)
        if m:
            flush()
            level, name = len(m.group(1)), m.group(2)
            if level == 1:          # the document title itself
                title = meta.get("title", name)
                stack = []
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        else:
            buf.append(line)
    flush()
    return ParsedDoc(title=title, meta=meta, sections=sections)


# A line that looks like a heading inside extracted PDF text: numbered
# ("5. Hotels", "3.2 Overtime") or a short line where every word is
# capitalised ("Fire Safety"). Wrapped body lines almost never match either.
PDF_NUM_HEAD = re.compile(r"^\d{1,2}(\.\d{1,2})*\.?\s+[A-Z][^.:]{2,60}$")
SMALL = {"and", "or", "of", "the", "a", "an", "to", "for", "in", "on", "&", "-"}


def _looks_like_heading(line: str) -> bool:
    if line.endswith((".", ",", ";", ":")) or len(line) > 70:
        return False
    if PDF_NUM_HEAD.match(line):
        return len(line.split()) <= 9
    words = line.split()
    return 1 <= len(words) <= 6 and words[0][0].isupper() and all(
        w[0].isupper() or w.lower() in SMALL for w in words) and not any(c.isdigit() for c in line)


def _ends_sentence(s: str) -> bool:
    return s.rstrip().endswith((".", ":", "!", "?", "%"))


def _dewrap(lines: list[str]) -> str:
    """Re-join lines that the PDF wrapped mid-sentence; keep list items and
    sentence ends on their own lines."""
    out: list[str] = []
    for line in (l.strip() for l in lines):
        if not line:
            continue
        if out and not _ends_sentence(out[-1]) and not re.match(r"^([-*•]|\d+\.)\s", line):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out).strip()


def parse_pdf(data: bytes, fallback_title: str) -> ParsedDoc:
    reader = PdfReader(io.BytesIO(data))
    info = reader.metadata or {}
    title = (getattr(info, "title", None) or "").strip() or fallback_title
    meta: dict = {}
    # Our corpus builder stores the front matter as "key=value; ..." in Subject.
    subject = (getattr(info, "subject", None) or "")
    for part in subject.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            meta[k.strip()] = v.strip()

    pages_text = [page.extract_text() or "" for page in reader.pages]
    # If the document numbers its headings, trust only numbered lines as headings.
    numbered = sum(bool(PDF_NUM_HEAD.match(l.strip())) for t in pages_text for l in t.splitlines()) >= 2
    sections: list[Section] = []
    heading = title
    for pno, text in enumerate(pages_text, start=1):
        buf: list[str] = []
        at_top = True

        def flush() -> None:
            nonlocal at_top
            lines = buf[:]
            buf.clear()
            # A sentence cut by the page break belongs to the previous page's section.
            if at_top and sections and sections[-1].heading == heading and not _ends_sentence(sections[-1].text):
                carry: list[str] = []
                while lines:
                    carry.append(lines.pop(0))
                    if _ends_sentence(carry[-1]):
                        break
                sections[-1].text = _dewrap(sections[-1].text.split("\n") + carry)
            at_top = False
            content = _dewrap(lines)
            if content:
                sections.append(Section(heading=heading, text=content, page=pno))

        for raw in text.splitlines():
            line = raw.strip()
            if not line or re.fullmatch(r"(Page )?\d+( of \d+)?", line) or line == title:
                continue
            if pno == 1 and heading == title and line in title:   # wrapped title line
                continue
            if line.startswith("Kestrelway Logistics |"):   # running header
                continue
            mv = re.match(r"^Version\s+(\S+)\s+\|\s+Effective\s+(\S+)", line)
            if mv:                                          # title-block metadata line
                meta.setdefault("version", mv.group(1))
                meta.setdefault("effective", mv.group(2))
                continue
            if _looks_like_heading(line) and (not numbered or PDF_NUM_HEAD.match(line)):
                flush()
                heading = f"{title} > {line}"
            else:
                buf.append(line)
        flush()
    return ParsedDoc(title=title, meta=meta, sections=sections, pages=len(reader.pages))


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def parse_docx(data: bytes, fallback_title: str) -> ParsedDoc:
    meta: dict = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))
        title = fallback_title
        try:
            core = ET.fromstring(z.read("docProps/core.xml"))
            t = core.find("{http://purl.org/dc/elements/1.1/}title")
            if t is not None and (t.text or "").strip():
                title = t.text.strip()
            sub = core.find("{http://purl.org/dc/elements/1.1/}subject")
            for part in ((sub.text or "") if sub is not None else "").split(";"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    meta[k.strip()] = v.strip()
        except KeyError:
            pass
    body = root.find(f"{W}body")
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            sections.append(Section(heading=" > ".join([title] + [h for _, h in stack]), text=content))
        buf.clear()

    for el in list(body) if body is not None else []:
        if el.tag == f"{W}p":
            style = el.find(f"{W}pPr/{W}pStyle")
            sval = style.get(f"{W}val", "") if style is not None else ""
            text = "".join(t.text or "" for t in el.iter(f"{W}t")).strip()
            if not text:
                continue
            m = re.match(r"(?i)heading\s*(\d)", sval)
            if sval.lower() == "title":
                title = text
            elif m:
                flush()
                lvl = int(m.group(1))
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                stack.append((lvl, text))
            else:
                buf.append(text)
        elif el.tag == f"{W}tbl":
            rows = []
            for tr in el.iter(f"{W}tr"):
                cells = ["".join(t.text or "" for t in tc.iter(f"{W}t")).strip() for tc in tr.iter(f"{W}tc")]
                rows.append("| " + " | ".join(cells) + " |")
            if rows:
                buf.append("\n".join(rows))
    flush()
    return ParsedDoc(title=title, meta=meta, sections=sections)


def parse_file(filename: str, data: bytes) -> ParsedDoc:
    stem = Path(filename).stem.replace("-", " ").replace("_", " ").title()
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(data, stem)
    if ext == ".docx":
        return parse_docx(data, stem)
    if ext in (".md", ".markdown", ".txt"):
        text = data.decode("utf-8", errors="replace")
        return parse_markdown(text, stem)
    raise ValueError(f"Unsupported file type: {ext or 'none'} (use PDF, DOCX, MD or TXT)")
