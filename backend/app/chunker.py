"""Heading-aware chunking.

Sections are split on paragraph boundaries and packed up to a target size.
Tables are never split in the middle. Each chunk also gets a short
"context header" (document title + section path) that is embedded and indexed
with it, so a chunk that only says "PKR 18,000 per night" still knows it is
about hotels in the travel policy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parsers import ParsedDoc

TARGET = 900     # characters
MAX = 1500
MIN = 200


@dataclass
class Chunk:
    ord: int
    heading: str
    page: int | None
    text: str
    ctx_text: str     # what gets embedded and keyword-indexed


def _blocks(text: str) -> list[str]:
    """Paragraphs, with markdown tables and bullet lists kept together."""
    out: list[str] = []
    cur: list[str] = []
    kind = None
    for line in text.splitlines():
        s = line.strip()
        k = "table" if s.startswith("|") else "list" if re.match(r"^([-*•]|\d+\.)\s", s) else "text"
        if not s:
            if cur:
                out.append("\n".join(cur))
                cur, kind = [], None
            continue
        if cur and k != kind and not (kind == "text" and k == "list"):
            out.append("\n".join(cur))
            cur = []
        cur.append(s)
        kind = k
    if cur:
        out.append("\n".join(cur))
    return [b for b in out if not re.fullmatch(r"\|[\s|:-]+\|", b)]


def _split_long(block: str) -> list[str]:
    if len(block) <= MAX or block.startswith("|"):
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > TARGET:
            parts.append(cur.strip())
            cur = ""
        cur += s + " "
    if cur.strip():
        parts.append(cur.strip())
    return parts


def chunk_document(doc: ParsedDoc) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in doc.sections:
        blocks = [p for b in _blocks(sec.text) for p in _split_long(b)]
        packed: list[str] = []
        cur = ""
        for b in blocks:
            if cur and len(cur) + len(b) > TARGET:
                packed.append(cur)
                cur = ""
            cur = f"{cur}\n\n{b}" if cur else b
        if cur:
            # A tiny tail is merged back instead of becoming its own chunk.
            if packed and len(cur) < MIN and len(packed[-1]) + len(cur) <= MAX:
                packed[-1] += "\n\n" + cur
            else:
                packed.append(cur)
        heading = sec.heading if sec.heading.startswith(doc.title) else f"{doc.title} > {sec.heading}"
        for text in packed:
            ctx = f"{heading}\n{text}"
            chunks.append(Chunk(ord=len(chunks), heading=heading, page=sec.page, text=text, ctx_text=ctx))
    return chunks
