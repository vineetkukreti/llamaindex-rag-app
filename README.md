# LlamaIndex RAG App

A minimal retrieval-augmented generation (RAG) API built with LlamaIndex and FastAPI: upload documents, index them, and ask questions over them.

## Features

- Builds a `VectorStoreIndex` from files in `data/` and persists it to `storage/`
- `POST /upload` to add files to the index. Uploads are idempotent: an unchanged file is skipped, and an edited file replaces its old version
- `POST /query` to ask a question (configurable `top_k`) and get an answer with sources
- `GET /health` health check
- Simple HTML UI served at `/`

## Tech stack

Python, FastAPI, LlamaIndex, OpenAI (`gpt-4o-mini` LLM, `text-embedding-3-small` embeddings), python-dotenv.

## Project structure

```
app/
  main.py      # FastAPI routes
  rag.py       # Index build/load, add documents, query
  ingest.py    # Content-addressed IDs, idempotent file sync
  config.py    # Env loading and paths
  static/      # index.html UI
data/          # Source documents (sample.txt included)
storage/       # Persisted index (generated, git-ignored)
evals/         # Offline retrieval eval harness + golden set
tests/         # pytest suite
run.sh         # Creates venv, installs deps, starts server
```

## Architecture

```mermaid
flowchart LR
  U[Upload / data/] --> I[Ingest: SimpleDirectoryReader]
  I --> D{Content hash<br/>already indexed?}
  D -- yes --> X[Skip]
  D -- "no: insert, then<br/>drop old version" --> C[Chunk into nodes]
  C --> E[Embed: text-embedding-3-small]
  E --> V[(VectorStoreIndex<br/>persisted to storage/)]
  Q[POST /query] --> R[Retrieve top-k]
  V --> R
  R --> S[Synthesize: gpt-4o-mini]
  S --> A[Answer + sources]
  G[evals/golden.jsonl] -.-> H[evals harness:<br/>recall@k, MRR, abstention, latency]
  R -.-> H
```

### Idempotent ingestion

Exact duplicates in the index take up top-k slots, and a stale copy of an edited file can still be retrieved and cited. `app/ingest.py` prevents both by giving each document the ID `<file>#<sha256 of file bytes>#<part>` and applying the difference between the IDs already indexed for that file and the IDs it should have:

- **Unchanged file:** nothing to do, and no embedding calls.
- **Edited file:** the new version is inserted, then the old one is deleted. If embedding fails, the old version stays searchable and a retry finishes the job.
- **Unreadable file** (e.g. a corrupt PDF): reported as `failed`, and any version already indexed is kept.
- **Older indexes:** entries created before this scheme have random IDs. They are matched by file path and replaced the next time that file is uploaded; until then, existing duplicates remain. Deleting `storage/` rebuilds everything from `data/`.

`POST /upload` returns per-file counts, e.g. `{"message": "Files: 1 added, 0 updated, 0 unchanged, 0 failed.", "files": {"added": 1, "updated": 0, "unchanged": 0, "failed": 0}}`.

Files are identified by name, so the same content uploaded under two names is indexed twice, and near-duplicates are not detected (see the stress test below).

## Evaluation harness

`evals/` is a self-contained retrieval eval (standard library only, no API key, deterministic):

- `golden.jsonl`: 15 answerable questions, each labelled with verbatim **evidence spans** (so labels do not depend on chunking), including a **table slice** (answers live only in a markdown table) and 5 **unanswerable** questions for abstention.
- `metrics.py`: recall@k (fraction of evidence spans in the top k), MRR, nearest-rank p50/p95, and correct/false abstention rates.
- `retriever.py`: an offline chunker plus a BM25 baseline, and a `LlamaIndexRetriever` adapter so the same harness can score the real vector index.
- `run_bench.py`: compares chunking configs. Run it with `make bench`.

Baseline results (BM25, k=3, abstain if top-1 BM25 score < 3.0), from `make bench`:

| chunk/overlap (chars) | chunks | recall@3 | MRR | table recall | correct abstain | false abstain | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| 200/0 | 15 | 0.867 | 0.767 | 1.000 | 0.80 | 0.07 | 0.009 | 0.012 |
| 400/60 | 8 | 1.000 | 0.933 | 1.000 | 1.00 | 0.13 | 0.006 | 0.009 |
| 800/120 | 5 | 1.000 | 1.000 | 1.000 | 1.00 | 0.13 | 0.005 | 0.007 |

Caveats: the corpus is tiny (3 docs), so larger chunks saturate recall. Here, recall measures whether the evidence was retrieved, not answer quality. Abstention is a retriever-score proxy, not an LLM-level refusal. Latency varies by machine. Faithfulness, $/query and LLM-judge agreement need the OpenAI-backed pipeline and are not reported yet. `tests/test_evals.py` freezes a regression floor on the golden set.

### Near-duplicate stress test

Real document stores hold stale versions and edited copies, but fixed benchmark corpora rarely do (see RARE, https://arxiv.org/html/2604.19047v1). `evals/near_dup.py` adds `n` synthetic distractor copies of every corpus document. In each copy, every gold evidence span loses one content word, so the copy is lexically almost identical to the original but no longer counts as relevant. The copies are built deterministically and need no API calls. Results from `make neardup` (BM25, chunks 400/60, k=3):

| near-dup copies/doc | chunks | recall@3 | Δ recall | MRR | Δ MRR | table recall |
|---|---|---|---|---|---|---|
| 0 | 8 | 1.000 | +0.000 | 0.933 | +0.000 | 1.000 |
| 1 | 16 | 0.933 | -0.067 | 0.756 | -0.178 | 1.000 |
| 3 | 32 | 0.667 | -0.333 | 0.456 | -0.478 | 1.000 |

With three near-duplicates per document, recall@3 falls by a third, because the distractors crowd the correct chunk out of the top 3. The usual mitigations are tested in the next section. Caveats: this tests lexical near-duplicates only, not paraphrased or semantically conflicting versions, and the corpus is tiny.

### Do near-duplicate filtering or MMR fix it?

Not when the copies disagree. `evals/rerank.py` implements a near-duplicate filter (drop a chunk whose token-set Jaccard similarity to an already kept chunk is at least t) and MMR (Carbonell & Goldstein, 1998). `evals/mitigations.py` scores both on the clean corpus and with three copies per document of two kinds: **corrupted** copies, which lost the evidence (as above), and **harmless** copies, which add a one-line banner and keep it. Results from `make mitigations` (BM25, chunks 400/60, k=3, 20 candidates fetched; cells are recall / MRR):

| strategy (recall / MRR) | clean | corrupted, orig. first | corrupted, orig. last | harmless, orig. first | harmless, orig. last |
|---|---|---|---|---|---|
| none | 1.000 / 0.933 | 0.667 / 0.456 | 0.667 / 0.311 | 1.000 / 0.967 | 0.933 / 0.900 |
| near-dup filter, t=0.9 | 1.000 / 0.933 | 0.600 / 0.411 | 0.400 / 0.200 | 1.000 / 0.967 | 1.000 / 0.933 |
| near-dup filter, t=0.7 | 1.000 / 0.933 | 0.333 / 0.300 | 0.067 / 0.067 | 1.000 / 0.967 | 1.000 / 0.933 |
| MMR, λ=0.9 | 1.000 / 0.933 | 0.733 / 0.489 | 0.667 / 0.356 | 1.000 / 0.967 | 1.000 / 0.933 |
| MMR, λ=0.7 | 1.000 / 0.933 | 0.667 / 0.456 | 0.600 / 0.311 | 1.000 / 0.967 | 1.000 / 0.933 |
| MMR, λ=0.5 | 1.000 / 0.933 | 0.467 / 0.356 | 0.333 / 0.189 | 1.000 / 0.967 | 1.000 / 0.933 |
| none, k=12 | 1.000 / 0.933 | 1.000 / 0.528 | 1.000 / 0.380 | 1.000 / 0.967 | 1.000 / 0.917 |

- **Harmless copies:** every setting recovers the one question that crowding loses when the originals are indexed last.
- **Corrupted copies:** the filter lowers recall, from 0.667 to between 0.067 and 0.600. It keeps the best-scoring chunk of each near-duplicate group, and relevance to the question does not say which copy is correct. MMR at λ=0.9 gains at most one question; λ=0.7 gains nothing and λ=0.5 loses at least three questions.
- **More context:** plain BM25 with k=12 finds all the evidence, but sends four times as many chunks to the LLM, including the contradicting copies.

So the app does not filter near-duplicates at query time. Choosing the right copy needs information that similarity lacks, such as version or source. Ingestion already handles one case: re-uploading a file under the same name replaces its old version.

Caveats: one question is worth 0.067 recall, so small differences mean little, and the settings are a fixed grid, not tuned. BM25 breaks score ties by index position, which is why both index orders are reported. These results are for BM25 on a tiny corpus; the app's dense retrieval has not been measured.

### Judge reliability (faithfulness)

An LLM judge usually scores faithfulness, so how much we can trust that score depends on how well the judge agrees with humans. `evals/judge.py` provides Cohen's kappa (Cohen, 1960: κ = (p_o − p_e)/(1 − p_e)), an offline `LexicalJudge` baseline, and an `LLMJudge` adapter that wraps any `complete(prompt) -> str` (tests use a stub, so no API calls are made). `evals/judge_labels.jsonl` holds 30 hand-labelled answers over the eval corpus: 18 faithful and 12 unfaithful, covering wrong numbers, swapped entities, negations and table lookups.

Results from `make judge` ("caught"/"missed" are counts of the 12 unfaithful answers; "false flag" counts faithful answers judged unfaithful):

| judge | n | accuracy | kappa | caught | missed | false flag |
|---|---|---|---|---|---|---|
| lexical@0.6 | 30 | 0.567 | 0.030 | 3 | 9 | 4 |
| lexical@0.8 | 30 | 0.667 | 0.342 | 9 | 3 | 7 |
| lexical@1.0 | 30 | 0.633 | 0.321 | 11 | 1 | 10 |

The token-overlap judge reaches only fair agreement (κ≈0.34). It flags faithful paraphrases and misses claims that reuse the context's words but invert their meaning (e.g. "larger chunks give more precise retrieval"). Treat it as a floor. To score the gpt-4o-mini judge on the same labels, run `python -m evals.run_judge --llm`; this is paid and needs `OPENAI_API_KEY`, and its numbers are not reported here yet. One author wrote all 30 labels, and n is small, so these kappas have wide uncertainty.

## Tests

```bash
make test      # python -m pytest -q -x
```

- `tests/test_evals.py`: regression floor for the retrieval eval harness.
- `tests/test_near_dup.py`: distractors contain no gold evidence, construction is deterministic, and recall must drop monotonically as copies are added (frozen floor/ceiling).
- `tests/test_mitigations.py`: filter and MMR behaviour on fixed rankings, no recall cost on the clean corpus, and a guard on the finding that filtering helps harmless copies and hurts corrupted ones.
- `tests/test_judge.py`: kappa against known values, stubbed LLM-judge parsing, and the frozen lexical-judge baseline.
- `tests/test_ingest.py`: idempotent sync logic against an in-memory fake index, plus integration tests against real LlamaIndex with a mock embedding model (no API calls). The integration tests are skipped if `llama-index` is not installed.
- `tests/test_api.py`: FastAPI endpoint tests with `app.rag` stubbed (no OpenAI calls). They cover request validation (`question` must be 1–2000 chars, `top_k` must be 1–20), upload path-traversal hardening (client filenames are reduced to a bare basename, and dotfiles are rejected), and all-or-nothing batch validation (one bad file means nothing is written). If `fastapi`/`httpx` are missing, these tests are skipped.

## Setup

```bash
cp .env.example .env   # add your OpenAI key
./run.sh
```

Or manually:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 (API docs at `/docs`).

## Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Used for the LLM and embeddings. |

## Status

Learning/demo project.
