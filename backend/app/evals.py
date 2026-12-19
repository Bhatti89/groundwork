"""Evaluation suite.

For each golden question:
  * retrieval is scored for three modes (BM25, vector, hybrid) with the same
    query vector: hit@1, hit@3, hit@k and MRR against the expected section;
  * the full answer pipeline runs once (hybrid) and is scored on
      - key-fact recall (deterministic string check),
      - correctness + faithfulness (LLM judge, when a key is set),
      - refusals: unanswerable questions must be refused, answerable ones must not;
  * latency is recorded.
It also suggests the refusal threshold that best separates answerable from
unanswerable questions by top vector similarity.

Run from the CLI:  python -m app.evals [--no-judge] [--limit N]
"""
from __future__ import annotations

import json
import re
import statistics
import time
import uuid
from pathlib import Path

from . import answer, llm, retrieval, store
from .config import ROOT_DIR, settings

GOLDEN = ROOT_DIR / "evals" / "golden.json"
MODES = ("bm25", "vector", "hybrid")

JUDGE = """You grade answers from a company-documents assistant. Reply in JSON only:
{"correct": true|false, "faithful": true|false, "reason": "<one short sentence>"}
- correct: the answer gives the same key facts as the reference answer (wording may differ; extra correct detail is fine; a missing or wrong number is not correct).
- faithful: every factual claim in the answer is supported by the quoted sources. Claims not found in the sources make it unfaithful."""


def load_golden() -> list[dict]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("’", "'"))


def _matches(src: dict, item: dict) -> bool:
    fname = Path(src.get("filename") or "").stem
    return fname == item["doc"] and item["section"].lower() in (src.get("heading") or "").lower()


def _rank(hits, item) -> int | None:
    for i, h in enumerate(hits, 1):
        if _matches(h.data, item):
            return i
    return None


def _fact_recall(text: str, facts: list[list[str]]) -> float:
    if not facts:
        return 1.0
    t = _norm(text)
    return sum(any(_norm(alt) in t for alt in group) for group in facts) / len(facts)


def _pct(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _save(run_id: str, status: str, config: dict, metrics: dict, results: list) -> None:
    with store._lock, store.db:
        store.db.execute("INSERT OR REPLACE INTO eval_runs VALUES(?,?,?,?,?,?)",
                         (run_id, time.time(), status, json.dumps(config), json.dumps(metrics),
                          json.dumps(results)))


def best_threshold(pos: list[float], neg: list[float]) -> dict | None:
    """Threshold on top similarity maximising balanced accuracy."""
    if not pos or not neg:
        return None
    best = None
    for t in sorted(set(pos + neg)):
        tpr = sum(p >= t for p in pos) / len(pos)
        tnr = sum(n < t for n in neg) / len(neg)
        bal = (tpr + tnr) / 2
        if best is None or bal > best["balanced_acc"]:
            best = {"threshold": round(t, 4), "balanced_acc": round(bal, 4), "answerable_kept": round(tpr, 4),
                    "unanswerable_refused": round(tnr, 4)}
    return best


def summarize(results: list[dict], judged: bool) -> dict:
    ans = [r for r in results if r["answerable"]]
    una = [r for r in results if not r["answerable"]]
    m: dict = {"n": len(results), "answerable": len(ans), "unanswerable": len(una), "retrieval": {}}
    for mode in MODES:
        ranks = [r["retrieval"][mode] for r in ans]
        m["retrieval"][mode] = {
            "hit@1": _pct([1.0 if x == 1 else 0.0 for x in ranks]),
            "hit@3": _pct([1.0 if x and x <= 3 else 0.0 for x in ranks]),
            f"hit@{settings.top_k}": _pct([1.0 if x else 0.0 for x in ranks]),
            "mrr": _pct([1 / x if x else 0.0 for x in ranks]),
        }
    m["fact_recall"] = _pct([r["fact_recall"] for r in ans])
    m["false_refusal_rate"] = _pct([1.0 if r["abstained"] else 0.0 for r in ans])
    m["refusal_accuracy"] = _pct([1.0 if r["abstained"] else 0.0 for r in una])
    m["citation_rate"] = _pct([1.0 if r["cited"] else 0.0 for r in ans if not r["abstained"]])
    if judged:
        js = [r for r in ans if r.get("judge")]
        m["accuracy"] = _pct([1.0 if r["judge"].get("correct") else 0.0 for r in js])
        m["faithfulness"] = _pct([1.0 if r["judge"].get("faithful") else 0.0 for r in js if not r["abstained"]])
    # Overall pass: answerable -> judged correct (or all facts found if not judged); unanswerable -> refused.
    m["pass_rate"] = _pct([1.0 if r["pass"] else 0.0 for r in results])
    lat = sorted(r["latency_ms"] for r in results)
    if lat:
        m["latency_p50_ms"] = lat[len(lat) // 2]
        m["latency_p95_ms"] = lat[int(0.95 * (len(lat) - 1))]
    by_type: dict[str, list[float]] = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(1.0 if r["pass"] else 0.0)
    m["by_type"] = {k: {"n": len(v), "pass_rate": _pct(v)} for k, v in by_type.items()}
    m["threshold"] = {"current": answer.threshold(),
                      "suggested": best_threshold([r["best_sim"] for r in ans if r["best_sim"] is not None],
                                                  [r["best_sim"] for r in una if r["best_sim"] is not None])}
    return m


def run(run_id: str | None = None, judge: bool = True, limit: int | None = None, verbose: bool = False) -> dict:
    run_id = run_id or new_run_id()
    golden = load_golden()[:limit] if limit else load_golden()
    judged = judge and settings.llm_enabled
    config = {"embedder": settings.embedder_name, "answer_model": settings.answer_model if settings.llm_enabled
              else "extractive (no key)", "judge_model": settings.fast_model if judged else None,
              "top_k": settings.top_k, "candidates": settings.candidates, "threshold": answer.threshold(),
              "chunks": int(len(store.index.ids)), "questions": len(golden)}
    results: list[dict] = []
    _save(run_id, "running", config, {"progress": 0, "total": len(golden)}, results)

    for i, item in enumerate(golden, 1):
        answerable = "doc" in item
        qvec = llm.embed_query(item["q"])
        ranks = {}
        for mode in MODES:
            res = retrieval.search(item["q"], mode=mode, qvec=qvec)
            ranks[mode] = _rank(res["hits"], item) if answerable else None

        t0 = time.perf_counter()
        out = answer.ask_sync(item["q"], log=False)
        if settings.llm_enabled and out.get("error"):
            # The API failed (rate limit / overload), not the system: wait and ask again once,
            # so an outage is not scored as a wrong answer.
            time.sleep(30)
            t0 = time.perf_counter()
            out = answer.ask_sync(item["q"], log=False)
        latency = round((time.perf_counter() - t0) * 1000)
        text = out.get("answer", "")
        r = {
            "id": item["id"], "type": item["type"], "q": item["q"], "answerable": answerable,
            "ref": item.get("ref"), "answer": text, "abstained": out.get("abstained", False),
            "cited": out.get("cited", []), "confidence": out.get("confidence"),
            "best_sim": None if out.get("sources") is None else _best_sim(item["q"], qvec),
            "retrieval": ranks, "latency_ms": latency, "mode": out.get("mode"),
            "sources": [{"n": s["n"], "title": s["title"], "heading": s["heading"]} for s in out.get("sources", [])],
            "expected": {"doc": item.get("doc"), "section": item.get("section")},
        }
        if answerable:
            r["fact_recall"] = _fact_recall(text, item.get("facts", []))
            if judged and not r["abstained"]:
                srcs = "\n\n".join(f"[{s['n']}] {s['heading']}\n{s['text']}" for s in out.get("sources", []))
                try:
                    r["judge"] = llm.generate_json(
                        JUDGE, f"QUESTION: {item['q']}\nREFERENCE: {item['ref']}\nANSWER: {text}\n\nSOURCES:\n{srcs}")
                except llm.LLMError as e:
                    r["judge"] = {"error": str(e)[:200]}
            elif judged:
                r["judge"] = {"correct": False, "faithful": True, "reason": "Refused an answerable question."}
            if "judge" in r and "correct" in r["judge"]:
                r["pass"] = bool(r["judge"]["correct"]) and not r["abstained"]
            else:
                r["pass"] = r["fact_recall"] == 1.0 and not r["abstained"]
        else:
            r["pass"] = r["abstained"]
        results.append(r)
        if verbose:
            print(f"{i:3d}/{len(golden)} {item['id']} {'PASS' if r['pass'] else 'FAIL'} "
                  f"ranks={ranks} {latency}ms  {text[:90]!r}")
        _save(run_id, "running", config, {"progress": i, "total": len(golden)}, results)

    metrics = summarize(results, judged)
    _save(run_id, "done", config, metrics, results)
    return {"id": run_id, "config": config, "metrics": metrics}


def rerun_api_errors(run_id: str) -> dict:
    """Re-ask only the questions whose answer fell back to extractive mode
    because the API failed, then recompute the metrics for that run."""
    r = get_run(run_id)
    golden = {g["id"]: g for g in load_golden()}
    results = r["results"]
    redo = [i for i, x in enumerate(results) if settings.llm_enabled and x.get("mode") != "llm"]
    for i in redo:
        item = golden[results[i]["id"]]
        out = answer.ask_sync(item["q"], log=False)
        x = results[i]
        x.update(answer=out.get("answer", ""), abstained=out.get("abstained", False), cited=out.get("cited", []),
                 confidence=out.get("confidence"), mode=out.get("mode"),
                 latency_ms=out.get("timings_ms", {}).get("total", x["latency_ms"]))
        if x["answerable"]:
            x["fact_recall"] = _fact_recall(x["answer"], item.get("facts", []))
            if not x["abstained"]:
                srcs = "\n\n".join(f"[{s['n']}] {s['heading']}\n{s['text']}" for s in out.get("sources", []))
                x["judge"] = llm.generate_json(
                    JUDGE, f"QUESTION: {item['q']}\nREFERENCE: {item['ref']}\nANSWER: {x['answer']}\n\nSOURCES:\n{srcs}")
            x["pass"] = bool(x.get("judge", {}).get("correct")) and not x["abstained"]
        else:
            x["pass"] = x["abstained"]
        print("re-asked", x["id"], "PASS" if x["pass"] else "FAIL", x["mode"])
    metrics = summarize(results, judged=bool(r["config"].get("judge_model")))
    _save(run_id, "done", r["config"] | {"reasked_after_api_error": [results[i]["id"] for i in redo]}, metrics, results)
    return metrics


def _best_sim(q: str, qvec) -> float | None:
    hits = store.index.search(qvec, 1)
    return round(hits[0][1], 4) if hits else None


def list_runs() -> list[dict]:
    with store._lock:
        rows = store.db.execute("SELECT id, created_at, status, config, metrics FROM eval_runs "
                                "ORDER BY created_at DESC LIMIT 30").fetchall()
    return [{"id": r["id"], "created_at": r["created_at"], "status": r["status"],
             "config": json.loads(r["config"]), "metrics": json.loads(r["metrics"])} for r in rows]


def get_run(run_id: str) -> dict | None:
    with store._lock:
        r = store.db.execute("SELECT * FROM eval_runs WHERE id=?", (run_id,)).fetchone()
    if not r:
        return None
    return {"id": r["id"], "created_at": r["created_at"], "status": r["status"], "config": json.loads(r["config"]),
            "metrics": json.loads(r["metrics"]), "results": json.loads(r["results"])}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = run(judge=not a.no_judge, limit=a.limit, verbose=True)
    print(json.dumps(out["metrics"], indent=2))
