# Groundwork

**RAG question answering with cited answers, and an honest "I don't know"**

Groundwork answers employees' questions from a company's own documents: HR policies, travel rules, claims procedures, safety manuals. Every sentence of the answer points to the exact section and page it came from, and the passage is shown next to the answer. When the documents don't cover a question, it says so instead of guessing.

![Ask: cited answer with the evidence panel](./assets/ask.png)

## Results

66 hand-written questions with reference answers: factual, paraphrased, multi-hop, false-premise, not covered, out of scope and prompt injection.

| Metric | Result |
| --- | --- |
| Overall pass rate | **66 / 66** |
| Answer accuracy (LLM judge vs reference) | 100% |
| Faithfulness (every claim in the cited sources) | 100% |
| Not-covered questions correctly refused | 11 / 11 |
| Answerable questions wrongly refused | 0 / 55 |
| Latency p50 / p95 | 1.2 s / 4.6 s |

| Retrieval (55 answerable) | hit@1 | hit@3 | hit@6 | MRR |
| --- | --- | --- | --- | --- |
| BM25 only | 84% | 93% | 96% | 0.89 |
| Vector only | 96% | 100% | 100% | 0.98 |
| Hybrid + MMR | 96% | 100% | 100% | 0.98 |

How it got there:

- The first run scored 63/64. The one failure was a false-premise question ("Why do we pay triple overtime?" when the policy says double): the model refused instead of correcting it. After fixing the prompt, two new false-premise questions that had never been tried were added to keep the fix honest. Both pass.
- Vector search alone already finds every answer on this set. BM25 still matters for exact codes and terms (grades, error codes), which is why hybrid is the default.
- The eval set was written by the same person who wrote the documents. It is useful for comparing versions of the system, not as an independent benchmark.

![Evals dashboard](./assets/evals.png)

## What it does

- **Cited answers:** each sentence carries `[n]` citations. Clicking one opens the source passage with the matching words highlighted. Citations to passages that were not retrieved are removed.
- **Refuses instead of guessing:** off-topic questions are refused before any model call; if the retrieved passages don't contain the answer, the model says so. Partial answers say which part is not covered.
- **Hybrid retrieval:** BM25 keyword search and dense vectors fused with Reciprocal Rank Fusion, then diversified with Maximal Marginal Relevance.
- **Structure-aware ingestion:** PDF, Word and Markdown, keeping page numbers, section headings and tables.
- **Follow-up questions:** "What about for G5?" is rewritten into a standalone question using the chat history.
- **Prompt-injection guard:** instructions inside documents are treated as data and ignored.
- **Knowledge gaps:** refused questions are grouped so the team knows which documents to write next.

![Refusal with retrieval trace](./assets/ask-refusal.png)

| Library | Insights |
| --- | --- |
| ![Library](./assets/library.png) | ![Insights](./assets/insights.png) |

## Architecture

```mermaid
flowchart LR
  UP[Upload<br/>PDF · DOCX · MD] --> PARSE[Parse<br/>pages · headings · tables]
  PARSE --> CHUNK[Heading-aware chunks]
  CHUNK --> EMB[Embeddings]
  EMB --> DB[(SQLite<br/>FTS5 + vectors)]
  Q[Question] --> RW[Rewrite follow-up]
  RW --> BM[BM25 top-30]
  RW --> VEC[Vector top-30]
  DB --> BM
  DB --> VEC
  BM --> RRF[RRF fusion + MMR top-6]
  VEC --> RRF
  RRF --> GATE[Refusal gate]
  GATE --> LLM[LLM, streamed]
  LLM --> CITE[Citation check]
```

## Tech stack

Python · FastAPI · SQLite FTS5 (BM25) · Gemini embeddings · Gemini Flash · server-sent events · React · TypeScript

The demo library belongs to Kestrelway Logistics, a fictional company: 14 documents written for this project so every answer can be checked.

## What's in this repository

The RAG engine: parsing, chunking, storage, hybrid retrieval, the cited answer pipeline and the evaluation suite.

| File | What it does |
| --- | --- |
| `backend/app/parsers.py` | PDF, Word and Markdown into sections that keep their heading path and page number |
| `backend/app/chunker.py` | Heading-aware chunks; tables are never split; each chunk carries a short context header |
| `backend/app/store.py` | SQLite in one file: documents, chunks, the FTS5 BM25 index, vectors, query logs and eval runs |
| `backend/app/retrieval.py` | Hybrid retrieval: BM25 and dense vectors fused with Reciprocal Rank Fusion, then MMR |
| `backend/app/answer.py` | Rewrite the follow-up, retrieve, refusal gate, generate with numbered sources, check every citation |
| `backend/app/llm.py` | Thin Gemini REST client (no SDK) that retries on rate limits, plus an offline embedder |
| `backend/app/evals.py` | The eval suite: retrieval per mode, key facts, LLM judge for accuracy and faithfulness, refusals |
| `evals/golden.json` | The 66 questions with reference answers |

Not in this repo: the HTTP API, the React app and the document library. If you're hiring and want to see the rest, email me (the address is on my profile) and I'll walk you through the whole system on a call.

The code is here to read and review, not to reuse. See [LICENSE](LICENSE).

© 2026 Wasil Nadeem. All rights reserved.
