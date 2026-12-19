"""Hybrid retrieval: BM25 (SQLite FTS5) + dense vectors, fused with
Reciprocal Rank Fusion, then diversified with MMR so one long section does
not fill every slot.

`mode` exists so the eval suite can compare keyword-only, vector-only and
hybrid on the same questions.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from . import llm, store
from .config import settings

STOP = set("""a an the and or of to in on for with at by from is are was were be been being do does did
i me my we our you your it its this that these those what which who whom how when where why can could
should would will shall may might must have has had not no yes if then than so as about into over under
please tell know any there their they them he she his her get got""".split())
RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    rrf: float = 0.0
    bm25_rank: int | None = None
    bm25: float | None = None
    vec_rank: int | None = None
    vec_sim: float | None = None
    mmr_pick: int | None = None
    data: dict = field(default_factory=dict)


def _fts_query(q: str) -> str | None:
    words = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in STOP and len(w) > 1]
    if not words:
        return None
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def _allowed(doc_ids: list[str] | None) -> set[int] | None:
    if not doc_ids:
        return None
    q = ",".join("?" * len(doc_ids))
    with store._lock:
        return {r[0] for r in store.db.execute(f"SELECT id FROM chunks WHERE doc_id IN ({q})", doc_ids)}


def bm25(q: str, k: int, allowed: set[int] | None) -> list[tuple[int, float]]:
    fq = _fts_query(q)
    if not fq:
        return []
    with store._lock:
        rows = store.db.execute(
            "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?",
            (fq, k * 3 if allowed else k)).fetchall()
    out = [(r[0], -r[1]) for r in rows if allowed is None or r[0] in allowed]
    return out[:k]


def _mmr(hits: list[Hit], vecs: dict[int, np.ndarray], k: int, lam: float = 0.75) -> list[Hit]:
    """Maximal Marginal Relevance over the fused list."""
    if len(hits) <= k:
        return hits
    top = max(h.rrf for h in hits)
    rel = {h.chunk_id: h.rrf / top for h in hits}
    chosen: list[Hit] = []
    pool = hits[:]
    while pool and len(chosen) < k:
        def score(h: Hit) -> float:
            v = vecs.get(h.chunk_id)
            if v is None or not chosen:
                return rel[h.chunk_id]
            red = max(float(v @ vecs[c.chunk_id]) for c in chosen if c.chunk_id in vecs) if any(
                c.chunk_id in vecs for c in chosen) else 0.0
            return lam * rel[h.chunk_id] - (1 - lam) * red
        best = max(pool, key=score)
        best.mmr_pick = len(chosen) + 1
        chosen.append(best)
        pool.remove(best)
    return chosen


def search(q: str, k: int | None = None, mode: str = "hybrid", doc_ids: list[str] | None = None,
           qvec: np.ndarray | None = None) -> dict:
    k = k or settings.top_k
    n = settings.candidates
    allowed = _allowed(doc_ids)
    t0 = time.perf_counter()

    kw = bm25(q, n, allowed) if mode in ("hybrid", "bm25") else []
    t1 = time.perf_counter()
    vec: list[tuple[int, float]] = []
    if mode in ("hybrid", "vector"):
        if qvec is None:
            qvec = llm.embed_query(q)
        vec = store.index.search(qvec, n, allowed)
    t2 = time.perf_counter()

    hits: dict[int, Hit] = {}
    for rank, (cid, s) in enumerate(kw, 1):
        h = hits.setdefault(cid, Hit(cid))
        h.bm25_rank, h.bm25 = rank, round(s, 3)
        h.rrf += 1 / (RRF_K + rank)
    for rank, (cid, s) in enumerate(vec, 1):
        h = hits.setdefault(cid, Hit(cid))
        h.vec_rank, h.vec_sim = rank, round(s, 4)
        h.rrf += 1 / (RRF_K + rank)
    fused = sorted(hits.values(), key=lambda h: -h.rrf)

    if mode == "hybrid" and len(store.index.ids):
        pos = {int(c): i for i, c in enumerate(store.index.ids)}
        vecs = {h.chunk_id: store.index.matrix[pos[h.chunk_id]] for h in fused[: k * 3] if h.chunk_id in pos}
        final = _mmr(fused[: k * 3], vecs, k)
    else:
        final = fused[:k]
    t3 = time.perf_counter()

    data = store.chunks_by_id([h.chunk_id for h in final])
    for h in final:
        h.data = data.get(h.chunk_id, {})
    best_sim = max((s for _, s in vec), default=None)
    return {
        "hits": final,
        "best_sim": best_sim,
        "keyword_hits": len(kw),
        "timings_ms": {"bm25": round((t1 - t0) * 1000, 1), "vector": round((t2 - t1) * 1000, 1),
                       "fuse": round((t3 - t2) * 1000, 1)},
    }


def hit_to_json(h: Hit, n: int) -> dict:
    d = h.data
    return {
        "n": n, "chunk_id": h.chunk_id, "doc_id": d.get("doc_id"), "title": d.get("title"),
        "heading": d.get("heading"), "page": d.get("page"), "text": d.get("text"),
        "version": d.get("version"), "effective": d.get("effective"), "department": d.get("department"),
        "scores": {"rrf": round(h.rrf, 5), "bm25_rank": h.bm25_rank, "bm25": h.bm25,
                   "vec_rank": h.vec_rank, "vec_sim": h.vec_sim},
    }
