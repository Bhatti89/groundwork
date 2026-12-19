"""Thin Gemini REST client (no SDK) plus an offline embedder.

Only three calls are needed: batch embeddings, one-shot generation and
streamed generation. Everything retries on 429/5xx with backoff, because the
free tier rate-limits often.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Iterator

import httpx
import numpy as np

from .config import settings

API = "https://generativelanguage.googleapis.com/v1beta"
_client = httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))


class LLMError(RuntimeError):
    pass


def _headers() -> dict:
    return {"x-goog-api-key": settings.gemini_api_key, "content-type": "application/json"}


def _post(url: str, body: dict, attempts: int = 7) -> dict:
    delay = 2.0
    for i in range(attempts):
        try:
            r = _client.post(url, headers=_headers(), json=body)
        except httpx.HTTPError as e:  # network blip
            if i == attempts - 1:
                raise LLMError(f"network error: {e}") from e
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504) and i < attempts - 1:
            # Gemini says how long to wait in the error body ("retryDelay": "37s").
            m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
            if "PerDay" in r.text:   # daily quota: waiting won't help
                raise LLMError(f"Gemini daily quota reached: {r.text[:200]}")
            time.sleep(min(float(m.group(1)) + 1, 65) if m else delay)
            delay = min(delay * 2, 30)
            continue
        raise LLMError(f"Gemini {r.status_code}: {r.text[:300]}")
    raise LLMError("Gemini: retries exhausted")


# ---------------------------------------------------------------- embeddings

def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


def _gemini_embed(texts: list[str], task: str) -> np.ndarray:
    out: list[list[float]] = []
    url = f"{API}/models/{settings.embed_model}:batchEmbedContents"
    for i in range(0, len(texts), 50):
        batch = texts[i : i + 50]
        body = {
            "requests": [
                {
                    "model": f"models/{settings.embed_model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": settings.embed_dim,
                }
                for t in batch
            ]
        }
        data = _post(url, body)
        out.extend(e["values"] for e in data["embeddings"])
    return _normalize(np.array(out, dtype=np.float32))


_TOKEN = re.compile(r"[a-z0-9]+")
HASH_DIM = 2048


def _hash_embed(texts: list[str]) -> np.ndarray:
    """Feature-hashed word + bigram + char-trigram vectors.

    A lexical stand-in for real embeddings so the whole app (ingest, search,
    evals) runs with no API key. It is clearly weaker on paraphrases; the eval
    dashboard shows by how much.
    """
    m = np.zeros((len(texts), HASH_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        words = _TOKEN.findall(text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            p = f"#{w}#"
            feats += [p[j : j + 3] for j in range(len(p) - 2)]
        counts: dict[int, float] = {}
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            idx, sign = h % HASH_DIM, 1.0 if (h >> 63) & 1 else -1.0
            counts[idx] = counts.get(idx, 0.0) + sign
        for idx, v in counts.items():
            m[row, idx] = math.copysign(1 + math.log(abs(v)), v) if v else 0.0
    return _normalize(m)


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    if not texts:
        return np.zeros((0, settings.embed_dim if settings.llm_enabled else HASH_DIM), np.float32)
    if settings.llm_enabled:
        return _gemini_embed(texts, task)
    return _hash_embed(texts)


def embed_query(text: str) -> np.ndarray:
    return embed([text], task="RETRIEVAL_QUERY")[0]


# ---------------------------------------------------------------- generation

def _gen_body(model: str, system: str, messages: list[dict], temperature: float, json_mode: bool) -> dict:
    # Gemini 2.x turns thinking off with a budget; Gemini 3+ takes a level.
    thinking = {"thinkingBudget": 0} if model.startswith("gemini-2") else {"thinkingLevel": "minimal"}
    cfg: dict = {"temperature": temperature, "thinkingConfig": thinking}
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages],
        "generationConfig": cfg,
    }


def _text_of(data: dict) -> str:
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        return ""
    return "".join(p.get("text", "") for p in parts)


def generate(system: str, user: str, model: str | None = None, temperature: float = 0.1,
             json_mode: bool = False) -> str:
    if not settings.llm_enabled:
        raise LLMError("LLM disabled: set GEMINI_API_KEY in backend/.env")
    model = model or settings.answer_model
    data = _post(f"{API}/models/{model}:generateContent",
                 _gen_body(model, system, [{"role": "user", "text": user}], temperature, json_mode))
    return _text_of(data)


def generate_json(system: str, user: str, model: str | None = None) -> dict:
    raw = generate(system, user, model=model or settings.fast_model, temperature=0.0, json_mode=True)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {}


def stream(system: str, user: str, model: str | None = None, temperature: float = 0.1) -> Iterator[str]:
    if not settings.llm_enabled:
        raise LLMError("LLM disabled: set GEMINI_API_KEY in backend/.env")
    model = model or settings.answer_model
    url = f"{API}/models/{model}:streamGenerateContent?alt=sse"
    body = _gen_body(model, system, [{"role": "user", "text": user}], temperature, False)
    delay = 2.0
    for attempt in range(6):
        with _client.stream("POST", url, headers=_headers(), json=body) as r:
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                text = r.read().decode("utf-8", "replace")
                if "PerDay" in text:
                    raise LLMError(f"Gemini daily quota reached: {text[:200]}")
                m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', text)
                time.sleep(min(float(m.group(1)) + 1, 65) if m else delay)
                delay = min(delay * 2, 30)
                continue
            if r.status_code != 200:
                raise LLMError(f"Gemini {r.status_code}: {r.read()[:300]!r}")
            for line in r.iter_lines():
                if line.startswith("data:"):
                    chunk = _text_of(json.loads(line[5:]))
                    if chunk:
                        yield chunk
            return
