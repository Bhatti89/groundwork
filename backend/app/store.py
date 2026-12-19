"""SQLite storage: documents, chunks, vectors, a BM25 index (FTS5), query
logs and eval runs. One file, no server.

Vectors are kept in memory as a normalised float32 matrix and searched by
brute-force cosine. That is exact and fast up to ~100k chunks; past that the
matrix would move to a vector index (HNSW / pgvector) behind the same API.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid

import numpy as np

from . import llm
from .chunker import chunk_document
from .config import settings
from .parsers import parse_file

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY, title TEXT, filename TEXT, department TEXT, owner TEXT,
  effective TEXT, version TEXT, pages INTEGER, chars INTEGER, sha256 TEXT UNIQUE,
  created_at REAL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER, heading TEXT, page INTEGER, text TEXT, ctx_text TEXT);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS vectors(
  chunk_id INTEGER, embedder TEXT, vec BLOB, PRIMARY KEY(chunk_id, embedder));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(body, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY, ts REAL, question TEXT, rewritten TEXT, answer TEXT,
  abstained INTEGER, confidence TEXT, latency_ms INTEGER, sources TEXT, feedback INTEGER);
CREATE TABLE IF NOT EXISTS eval_runs(
  id TEXT PRIMARY KEY, created_at REAL, status TEXT, config TEXT, metrics TEXT, results TEXT);
"""

_lock = threading.RLock()


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(settings.db_path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA journal_mode=WAL")
    return con


db = connect()
db.executescript(SCHEMA)


class VectorIndex:
    def __init__(self) -> None:
        self.ids = np.zeros(0, dtype=np.int64)
        self.matrix = np.zeros((0, 1), dtype=np.float32)

    def reload(self) -> None:
        with _lock:
            rows = db.execute(
                "SELECT v.chunk_id, v.vec FROM vectors v JOIN chunks c ON c.id=v.chunk_id "
                "WHERE v.embedder=? ORDER BY v.chunk_id", (settings.embedder_name,)).fetchall()
        if not rows:
            self.ids, self.matrix = np.zeros(0, dtype=np.int64), np.zeros((0, 1), np.float32)
            return
        self.ids = np.array([r[0] for r in rows], dtype=np.int64)
        self.matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    def search(self, q: np.ndarray, k: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not len(self.ids):
            return []
        sims = self.matrix @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            cid = int(self.ids[i])
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, float(sims[i])))
            if len(out) == k:
                break
        return out


index = VectorIndex()
index.reload()


def ensure_vectors() -> int:
    """Embed any chunk that has no vector for the active embedder."""
    with _lock:
        rows = db.execute(
            "SELECT c.id, c.ctx_text FROM chunks c LEFT JOIN vectors v "
            "ON v.chunk_id=c.id AND v.embedder=? WHERE v.chunk_id IS NULL ORDER BY c.id",
            (settings.embedder_name,)).fetchall()
    if rows:
        vecs = llm.embed([r["ctx_text"] for r in rows])
        with _lock, db:
            db.executemany("INSERT OR REPLACE INTO vectors VALUES(?,?,?)",
                           [(r["id"], settings.embedder_name, v.tobytes()) for r, v in zip(rows, vecs)])
    index.reload()
    return len(rows)


def ingest(filename: str, data: bytes) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    with _lock:
        dup = db.execute("SELECT id, title FROM documents WHERE sha256=?", (sha,)).fetchone()
    if dup:
        return {"id": dup["id"], "title": dup["title"], "duplicate": True}

    t0 = time.perf_counter()
    doc = parse_file(filename, data)
    chunks = chunk_document(doc)
    if not chunks:
        raise ValueError("No readable text found in this file (is it a scanned image?).")
    vecs = llm.embed([c.ctx_text for c in chunks])

    doc_id = uuid.uuid4().hex[:12]
    m = doc.meta
    with _lock, db:
        db.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
            doc_id, doc.title, filename, m.get("department"), m.get("owner"), m.get("effective"),
            m.get("version"), doc.pages, sum(len(c.text) for c in chunks), sha, time.time()))
        for c, v in zip(chunks, vecs):
            cur = db.execute("INSERT INTO chunks(doc_id, ord, heading, page, text, ctx_text) VALUES(?,?,?,?,?,?)",
                             (doc_id, c.ord, c.heading, c.page, c.text, c.ctx_text))
            cid = cur.lastrowid
            db.execute("INSERT INTO chunks_fts(rowid, body) VALUES(?,?)", (cid, c.ctx_text))
            db.execute("INSERT INTO vectors VALUES(?,?,?)", (cid, settings.embedder_name, v.tobytes()))
    index.reload()
    return {"id": doc_id, "title": doc.title, "chunks": len(chunks), "pages": doc.pages,
            "ms": round((time.perf_counter() - t0) * 1000), "duplicate": False}


def delete_document(doc_id: str) -> bool:
    with _lock, db:
        ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
        for cid in ids:
            db.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
            db.execute("DELETE FROM vectors WHERE chunk_id=?", (cid,))
        n = db.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount
    index.reload()
    return n > 0


def list_documents() -> list[dict]:
    with _lock:
        rows = db.execute(
            "SELECT d.*, COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON c.doc_id=d.id "
            "GROUP BY d.id ORDER BY d.department, d.title").fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str) -> dict | None:
    with _lock:
        d = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if not d:
            return None
        cs = db.execute("SELECT id, ord, heading, page, text FROM chunks WHERE doc_id=? ORDER BY ord",
                        (doc_id,)).fetchall()
    return {**dict(d), "chunks": [dict(c) for c in cs]}


def chunks_by_id(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    q = ",".join("?" * len(ids))
    with _lock:
        rows = db.execute(
            f"SELECT c.id, c.doc_id, c.ord, c.heading, c.page, c.text, d.title, d.filename, d.version, "
            f"d.effective, d.department FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id IN ({q})",
            ids).fetchall()
    return {r["id"]: dict(r) for r in rows}


def log_query(**kw) -> int:
    with _lock, db:
        cur = db.execute(
            "INSERT INTO queries(ts, question, rewritten, answer, abstained, confidence, latency_ms, sources) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (time.time(), kw["question"], kw.get("rewritten"), kw.get("answer"), int(kw.get("abstained", 0)),
             kw.get("confidence"), kw.get("latency_ms"), json.dumps(kw.get("sources", []))))
        return cur.lastrowid


def set_feedback(qid: int, value: int) -> None:
    with _lock, db:
        db.execute("UPDATE queries SET feedback=? WHERE id=?", (value, qid))
