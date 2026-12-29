# LlamaIndex RAG App

A minimal retrieval-augmented generation (RAG) API built with LlamaIndex and FastAPI: upload documents, index them, and ask questions over them.

## Features

- Builds a `VectorStoreIndex` from files in `data/` and persists it to `storage/`
- `POST /upload` to add files to the index. Uploads are idempotent: an unchanged file is skipped, and an edited file replaces its old version. Files with no usable text are reported as failed, with a reason
- `GET /documents` to list documents and `DELETE /documents/{name}` to remove one from disk and from the index
- Files deleted, added or edited while the app was down are picked up the next time the index is loaded
- `POST /query` to ask a question (configurable `top_k`) and get an answer with sources
- Answers are restricted to the retrieved excerpts, with a fixed "I don't know" reply when they lack the answer (`app/prompts.py`)
- `GET /health` health check
- Slow requests do not hold up others: questions can be asked while files are being indexed (see [Concurrency](#concurrency))
- Simple HTML UI served at `/`. Text from uploaded documents is shown as text, never as HTML

## Tech stack

Python, FastAPI, LlamaIndex, OpenAI (`gpt-4o-mini` LLM, `text-embedding-3-small` embeddings), python-dotenv.

## Project structure

```
app/
  main.py      # FastAPI routes
  rag.py       # Index build/load, add documents, query
  prompts.py   # Versioned grounding prompt
  decode.py    # Text file decoding: UTF-8/16/32, Windows-1252, or a reason
  ingest.py    # Content-addressed IDs, idempotent file sync, removal
  locks.py     # Which steps may overlap when requests share the index
  config.py    # Env loading and paths
  security.py  # Content Security Policy for the UI
  static/      # index.html and app.js UI
data/          # Source documents (sample.txt included)
storage/       # Persisted index (generated, git-ignored)
evals/         # Offline retrieval and judge evals + golden set
tests/         # pytest suite
run.sh         # Creates venv, installs deps, starts server
```

## Architecture

```mermaid
flowchart LR
  U[Upload / data/] --> I[Ingest: SimpleDirectoryReader]
  I --> D{Content hash<br/>already indexed?}
  D -- yes --> X[Skip]
  I -- no usable text --> F[Failed, with reason]
  D -- "no: insert, then<br/>drop old version" --> C[Chunk into nodes]
  C --> E[Embed: text-embedding-3-small]
  E --> V[(VectorStoreIndex<br/>persisted to storage/)]
  Q[POST /query] --> R[Retrieve top-k]
  V --> R
  R --> S["Synthesize: gpt-4o-mini<br/>+ grounding prompt"]
  S --> A[Answer + sources]
  G[evals/golden.jsonl] -.-> H[evals harness:<br/>recall@k, MRR, abstention, latency]
  R -.-> H
```

### Idempotent ingestion

Exact duplicates in the index take up top-k slots, and a stale copy of an edited file can still be retrieved and cited. `app/ingest.py` prevents both by giving each document the ID `<file>#<sha256 of content>#<part>` (the content is the file's bytes for a PDF and the decoded text for `.txt` and `.md`) and applying the difference between the IDs already indexed for that file and the IDs it should have:

- **Unchanged file:** nothing to do, and no embedding calls.
- **Edited file:** the new version is inserted, then the old one is deleted. If embedding fails, the old version stays searchable and a retry finishes the job.
- **Unreadable file** (e.g. a corrupt PDF): reported as `failed`, and any version already indexed is kept.
- **File with no text** (blank, or a scanned PDF): reported as `failed`, and any version already indexed is removed, because its text is no longer in the file.
- **Older indexes:** entries created before this scheme have random IDs. They are matched by file path and replaced the next time the index is loaded.

`POST /upload` returns the counts and an entry for each file:

```json
{
  "message": "Files: 1 added, 0 updated, 0 unchanged, 1 failed.",
  "files": {"added": 1, "updated": 0, "unchanged": 0, "failed": 1},
  "details": [
    {"name": "notes.txt", "status": "added", "reason": null},
    {"name": "blank.txt", "status": "failed", "reason": "No text was found in the file."}
  ]
}
```

Files are identified by name, so the same content uploaded under two names is indexed twice, and near-duplicates are not detected (see the stress test below).

### Files that cannot be read properly

LlamaIndex decodes `.txt` and `.md` files as UTF-8 and silently drops bytes that do not fit. Such files, and files with no text at all, used to be reported as `added`. `app/decode.py` now decodes text files, and each problem comes back as a `reason` in the upload response, in the UI and in the server log:

| File | Before | Now |
|---|---|---|
| Blank, or a PDF with no text layer | `added`, with an empty chunk | `failed` |
| UTF-16 | `added`, with a NUL after most letters | `added`, read correctly |
| Windows-1252 | `added`, "café" stored as "caf" | `added`, read correctly, with a warning to check it |
| UTF-8 with damaged bytes | `added`, damage dropped silently | `added`, each damaged spot marked with U+FFFD (the replacement character), with a warning |
| Binary data, or an unrecognised encoding | `added`, as garbage | `failed`, asks for UTF-8 |
| PDF with some pages that have no text | `added`, with empty chunks | `added`, with a count of the pages skipped |

Existing indexes are repaired the next time they are loaded: garbled files are embedded again and empty chunks are removed. Plain UTF-8 files and PDFs are not embedded again.

Limits: Windows-1252 is a guess, so text in another Western encoding can come out with a few wrong characters. Very short non-UTF-8 files with many accents are refused. Text extracted from PDFs is checked only for being blank, not for being garbled. A binary file that an older version indexed is now reported as `failed`, but its old entry stays until you `DELETE` it.

### Deleted documents

Once `storage/` existed, the app never looked at `data/` again, so a file deleted from `data/` could still be retrieved, quoted and cited. Now the saved index is brought in line with `data/` when it is loaded, which happens on the first request that needs it (not at process start):

- **Deleted files** are removed from the index and from the files in `storage/`. This is saved before anything is embedded, so it does not depend on the embedding API being up.
- **New and edited files** are indexed. Unchanged files are parsed again but not embedded again.
- **An empty or missing `data/`** is more likely a folder that failed to mount than a deliberate clear-out. If the saved index still has documents, `/query` and `/upload` return 503 and nothing is changed. Restore the files, or delete `storage/` to start empty.

`DELETE /documents/{name}` does the same for one file straight away, without embedding calls. `GET /documents` shows for each name whether it is `on_disk` and `indexed`.

Limits: a file removed by hand while the app is running stays searchable until a restart or a `DELETE`. Each server process holds its own copy of the index, so run a single worker (as `run.sh` does); otherwise the others keep the deleted text. Backups, copies under another name, and text already sent to OpenAI are not affected, and nothing is securely erased from the disk.

### Untrusted document text in the UI

The UI lists the passages behind each answer, so whoever wrote an uploaded document controls text on the page. The source list was once built with `innerHTML`, so a document containing `<img src=x onerror=...>` ran its script for anyone whose question retrieved that passage. Two layers now prevent this:

- **Rendering:** `app/static/app.js` creates elements and sets file names and passages as text.
- **Content Security Policy:** `/` is served with the policy in `app/security.py`. It allows scripts only from the app itself and blocks inline scripts and event handlers, so markup that slips in through a future bug still does not run.

`tests/test_ui_xss.py` checks each layer separately in headless Chrome, including a control showing that the test payload does run when neither layer is in place.

This covers scripts in the browser only. A document can still contain instructions aimed at the LLM (prompt injection), and the API has no authentication (anyone who can reach it can also delete documents), so do not expose the app publicly as it is.

## Evaluation harness

The core of `evals/` is a self-contained retrieval eval (standard library only, no API key, deterministic):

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

Caveats: the corpus is tiny (3 docs), so larger chunks saturate recall. With the app's own splitter it would be just 3 chunks, all of which the default `top_k` of 3 returns, so the app's search is measured on [SciFact](#vector-search-on-a-public-benchmark-scifact) instead. Here, recall measures whether the evidence was retrieved, not answer quality. Abstention is a retriever-score proxy, not an LLM-level refusal. Latency varies by machine. Faithfulness, $/query and LLM-judge agreement need the OpenAI-backed pipeline and are not reported yet. `tests/test_evals.py` freezes a regression floor on the golden set.

### Vector search on a public benchmark (SciFact)

`evals/scifact.py` runs the app's kind of index (LlamaIndex's default splitter and `VectorStoreIndex`) on SciFact: 5,183 scientific abstracts and 300 claims, each labelled with the abstracts that bear on it (Wadden et al., 2020, https://arxiv.org/abs/2004.14974; BEIR version, https://arxiv.org/abs/2104.08663). It compares dense search with BM25 and with a hybrid of the two (reciprocal rank fusion, Cormack et al., 2009). Recall@k is the share of a claim's labelled abstracts found in the top k chunks, so k means the same as the app's `top_k`.

Results from `make scifact`, with the free local model `BAAI/bge-small-en-v1.5`:

| ranker | recall@1 | recall@3 | recall@5 | recall@10 | recall@20 | nDCG@10 | published nDCG@10 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.533 | 0.677 | 0.730 | 0.782 | 0.827 | 0.669 | 0.679 / 0.665 ([Pyserini](https://castorini.github.io/pyserini/2cr/beir.html), flat / multifield) |
| dense | 0.579 | 0.710 | 0.769 | 0.845 | 0.875 | 0.720 | 0.713 ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)) |
| hybrid | 0.576 | 0.706 | 0.765 | 0.835 | 0.896 | 0.714 | |

Differences in recall, with paired 95% bootstrap intervals over the 300 claims (selected rows; the command prints all of them):

| difference | mean | 95% interval |
|---|---|---|
| dense: k=5 minus k=3 | +0.059 | [+0.035, +0.084] |
| dense: k=10 minus k=5 | +0.077 | [+0.049, +0.108] |
| dense: k=20 minus k=10 | +0.030 | [+0.013, +0.048] |
| BM25 minus dense, k=3 | -0.032 | [-0.080, +0.014] |
| BM25 minus dense, k=10 | -0.063 | [-0.109, -0.020] |
| hybrid minus dense, k=3 | -0.003 | [-0.039, +0.033] |
| hybrid minus dense, k=20 | +0.021 | [-0.015, +0.053] |

- **The harness agrees with published scores** to within about 0.01 nDCG, which is a check on the splitter, search and metric code together.
- **The default `top_k` of 3 leaves evidence behind.** Going from 3 to 10 chunks raises recall from 0.710 to 0.845. The default is unchanged, because this does not show whether the extra chunks lead to better answers.
- **No clear gain from hybrid search.** Every interval for hybrid minus dense includes zero, so the app stays with dense search alone.

Caveats: the app embeds with `text-embedding-3-small`, which has not been measured, and also embeds file metadata, which this eval leaves out. Nearly every abstract fits in one chunk, so this says little about chunk size or long documents. The intervals are not adjusted for making several comparisons.

```bash
python -m evals.scifact                 # shows the plan, sends nothing
pip install fastembed && make scifact   # free, local; downloads SciFact (2.8 MB) and the model
python -m evals.scifact --download --openai text-embedding-3-small   # paid, needs OPENAI_API_KEY
```

The first run took 8 minutes on a laptop CPU, most of it embedding. Vectors are cached in `evals/.cache/` (git-ignored), so a repeat takes about 30 seconds and makes no embedding calls.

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

Caveats: one question is worth 0.067 recall, so small differences mean little, and the settings are a fixed grid, not tuned. BM25 breaks score ties by index position, which is why both index orders are reported. These results are for BM25 on a tiny corpus; the filters have not been tested with dense retrieval.

### Judge reliability (faithfulness)

An LLM judge usually scores faithfulness, so how much we can trust that score depends on how well the judge agrees with humans. `evals/judge.py` provides Cohen's kappa (Cohen, 1960: κ = (p_o − p_e)/(1 − p_e)), an offline `LexicalJudge` baseline, and an `LLMJudge` adapter that wraps any `complete(prompt) -> str` (tests use a stub, so no API calls are made). `evals/judge_labels.jsonl` holds 30 hand-labelled answers over the eval corpus: 18 faithful and 12 unfaithful, covering wrong numbers, swapped entities, negations and table lookups.

Results from `make judge` ("caught"/"missed" are counts of the 12 unfaithful answers; "false flag" counts faithful answers judged unfaithful):

| judge | n | accuracy | kappa | caught | missed | false flag |
|---|---|---|---|---|---|---|
| lexical@0.6 | 30 | 0.600 | 0.062 | 2 | 10 | 2 |
| lexical@0.8 | 30 | 0.700 | 0.384 | 8 | 4 | 5 |
| lexical@1.0 | 30 | 0.633 | 0.321 | 11 | 1 | 10 |

The token-overlap judge reaches only fair agreement (κ≈0.38). It flags faithful paraphrases and misses claims that reuse the context's words but invert their meaning (e.g. "larger chunks give more precise retrieval"). Treat it as a floor. The gpt-4o-mini judge has not been measured yet. One author wrote all 30 labels, and n is small, so these kappas have wide uncertainty.

Three answers about a table (j28–j30) used to be paired with rows that had no headings, so nothing in the passage supported "per 1M tokens". The headings are now included. For lexical@0.8 this clears two false flags but also hides a wrong price, moving kappa from 0.342 to 0.384.

#### A high kappa can hide a blind spot

Most of the faithful answers above copy their passage, so they are easy. `make judge` therefore also counts correct verdicts by kind of answer, and adds a second set, `evals/judge_hard.jsonl`. It takes ten corpus passages and gives each one a **reworded** answer that it supports and a **half-supported** answer, which adds one claim the passage does not make. Two local models were run as judges alongside the word-overlap one:

| labels | the answer is | kind | lexical@0.8 | gemma3:270m | translategemma:4b |
|---|---|---|---|---|---|
| main | faithful | copied | 11/14 | 14/14 | 14/14 |
| main | faithful | reworded | 0/2 | 2/2 | 2/2 |
| main | faithful | table lookup | 2/2 | 2/2 | 2/2 |
| main | unfaithful | contradiction | 3/5 | 0/5 | 4/5 |
| main | unfaithful | wrong detail | 4/6 | 0/6 | 6/6 |
| main | unfaithful | half-supported | 1/1 | 0/1 | 1/1 |
| hard | faithful | reworded | 0/10 | 10/10 | 9/10 |
| hard | unfaithful | half-supported | 9/10 | 0/10 | 3/10 |
| **main set, all kinds** | | **accuracy / kappa** | 0.700 / 0.384 | 0.600 / 0.000 | 0.967 / 0.930 |

- **translategemma:4b looks nearly perfect on the main set (κ = 0.93), yet it passes 7 of the 10 half-supported answers.** The main set has only one answer of that kind, so its kappa could not show this.
- **The word-overlap judge rewards copying.** It rejects all 12 reworded answers. Its 9/10 on half-supported answers comes from the same habit, since the added claim uses new words.
- **gemma3:270m passes every answer.** Read the faithful and unfaithful rows together: a judge that always says yes gets every faithful row right.

```bash
python -m evals.run_judge --ollama MODEL   # free, local
python -m evals.run_judge --llm            # gpt-4o-mini: 50 paid calls, needs OPENAI_API_KEY
```

Caveats: **the hard labels were drafted by an AI and no person has reviewed them.** They were committed before any judge scored the answers, are reported only as counts, and are kept out of kappa and the calibration below. The groups are tiny. translategemma is a translation model, used because it was already installed, and a second run gave the same number of errors on each set. The table says nothing about `gpt-4o-mini`, which has not been measured. A third local model, qwen3-vl:2b, returned an empty reply instead of a verdict, so it has no result.

### Correcting a pass rate for the judge's mistakes

"The judge passed 65% of answers" does not mean 65% are faithful. `evals/calibrate.py` uses the hand labels to measure how often a judge passes faithful answers (TPR) and unfaithful ones (FPR), then corrects the raw rate: p = (raw − FPR) / (TPR − FPR) (Rogan & Gladen, 1978; applied to LLM judges by Rizzuto et al., https://arxiv.org/abs/2612.25066). The interval includes the uncertainty in TPR and FPR as well as the sampling noise.

Results from `make calibrate` for a **hypothetical** run: 200 answers, 80% truly faithful, with each judge erring exactly as it does on the labels. The corrected value is therefore close to 0.80 by construction; the raw rate and the interval are the results.

| judge | TPR | FPR | raw pass rate | corrected | 95% interval | labels for ±0.10 (faithful / unfaithful) |
|---|---|---|---|---|---|---|
| lexical@0.6 | 16/18 | 10/12 | 0.880 | 0.840 | [0.000, 1.000] | judge > 9816 answers first |
| lexical@0.8 | 13/18 | 4/12 | 0.645 | 0.801 | [0.340, 1.000] | judge > 749 answers first |
| lexical@1.0 | 8/18 | 1/12 | 0.370 | 0.794 | [0.209, 1.000] | judge > 950 answers first |

- **The raw rate misleads.** lexical@0.6 looks closest to the truth (0.880), yet it passes faithful and unfaithful answers almost equally often, so its interval is [0, 1].
- **These judges cannot support a ±0.10 claim.** With 200 answers judged, sampling noise alone is too large, however many labels are added.

The last column comes from a planner that finds the fewest extra labels for a target width. It is our own derivation from the interval's variance, not a published rule, and it assumes TPR and FPR stay near their current values.

**Which interval?** The paper uses a delta-method interval. We computed the exact coverage of its nominal 95% interval at this repo's 18/12 labels, with 200 answers judged, against the small-sample interval of Lang & Reiczigel (2014) as given in Lee et al. (https://arxiv.org/abs/2511.21140):

| judge TPR / FPR | true rate | labels (faithful/unfaithful) | delta | adjusted |
|---|---|---|---|---|
| 0.61 / 0.25 | 0.60 | 18/12 | 0.996 | 0.988 |
| 0.61 / 0.25 | 0.80 | 18/12 | 0.966 | 0.966 |
| 0.61 / 0.25 | 0.95 | 18/12 | 0.933 | 0.952 |
| 0.95 / 0.05 | 0.60 | 18/12 | 0.973 | 0.982 |
| 0.95 / 0.05 | 0.80 | 18/12 | 0.936 | 0.984 |
| 0.95 / 0.05 | 0.95 | 18/12 | 0.750 | 0.986 |

With a strong judge and a high pass rate, the delta interval contains the truth only 75% of the time, because a judge that makes no mistakes on a few labels is treated as perfect. The adjusted interval is the default. Label sets where the judge looks uninformative (TPR ≤ FPR) give no interval and are excluded from these figures.

To correct your own run, pass its counts:

```bash
python -m evals.calibrate --passed 170 --total 200 --tpr 17/18 --fpr 1/12
```

Caveats: the correction assumes the judge errs on your answers as often as on the labels, which come from one author and a tiny corpus. If the raw rate falls outside [FPR, TPR], the output flags it. Do not correct the labelled set itself, since that only returns the human pass rate.

### Does the grounding prompt stop unsupported answers?

**Not shown yet.** LlamaIndex's default prompt says to use the context "and not prior knowledge", but not what to do when the context lacks the answer. The app now sends its own versioned prompt (`app/prompts.py`), which asks for a fixed "I don't know" sentence in that case, both in the first LLM call and in refine calls. Motivation: a study of one RAG system in which removing the grounding instruction caused substantial hallucination (https://arxiv.org/abs/2612.37218; we read only the abstract).

`evals/grounding.py` compares it with LlamaIndex's default and with no rule at all, over the same retrieved chunks (BM25, chunks 400/60, k=3), on three kinds of question:

- **Answerable** (15): the evidence is in the context, so refusing is a cost.
- **Withheld** (15): the same questions with every chunk that holds the evidence removed. The context is on topic but lacks the answer.
- **Off-topic** (5): the golden set's unanswerable questions.

The only complete run so far uses `gemma3:270m`, a very small local model:

| model | prompt | refused: withheld (want all) | refused: off-topic (want all) | refused: answerable (want 0) | empty answers |
|---|---|---|---|---|---|
| gemma3:270m | no-rule | 0/15 | 0/5 | 0/15 | 2/35 |
| gemma3:270m | llamaindex-default | 0/15 | 0/5 | 0/15 | 19/35 |
| gemma3:270m | grounded-v1 | 4/15 | 1/5 | 7/15 | 3/35 |

- **The rule reaches the model, but this model cannot apply it.** Only the grounded prompt produced refusals, yet it refused answerable questions at least as often as unanswerable ones. That is no evidence of better grounding.
- **This says little about `gpt-4o-mini`**, the app's model, which has not been measured. Many of the small model's other answers were empty or wrong even with the evidence in front of it.

To measure a model that matters:

```bash
python -m evals.grounding                                     # shows the plan (105 calls), sends nothing
python -m evals.grounding --ollama MODEL --out answers.jsonl  # free, local
python -m evals.grounding --openai gpt-4o-mini --out answers.jsonl  # paid, needs OPENAI_API_KEY
```

Caveats: refusals are detected by a phrase heuristic on the first sentence, so read `answers.jsonl` before trusting a small difference. Answers are not scored for correctness. Local results vary slightly between runs even at temperature 0: across four runs, with differing token limits and concurrency, the grounded prompt refused 4–5 withheld and 6–8 answerable questions.

## Concurrency

Answering a question or embedding a file means waiting for OpenAI. The routes that do this run in worker threads, and `app/locks.py` defines what may overlap:

| While this is running | Queries | Uploads and deletes | `/health` |
|---|---|---|---|
| An answer is being written | run | run | answers |
| A file is being embedded | run, on the old version | wait | answers |
| The index is loading for the first time | wait | wait | answers |

A changed file is embedded first and swapped in afterwards in one step, so a query sees all of the old version or all of the new one. If embedding fails, that file's old version stays.

Measured on one laptop with a real server, mock embeddings and a fake model that takes 2 seconds per answer (one run each, `/health` called 0.3 s after the queries):

| Queries at once | `/health` before | `/health` after | All answered before | All answered after |
|---|---|---|---|---|
| 1 | 1.7 s | 1 ms | 2.0 s | 2.1 s |
| 5 | 3.7 s | 2 ms | 10.1 s | 2.0 s |

Limits: the locks cover one process, so run a single server worker per `storage/` directory. Requests share FastAPI's pool of worker threads (40 by default). When all are busy, further requests wait, except `/health`.

## Tests

```bash
make test      # python -m pytest -q -x
```

- `tests/test_evals.py`: regression floor for the retrieval eval harness.
- `tests/test_scifact.py`: the SciFact benchmark on a tiny stand-in archive, with nothing downloaded: metrics and rank fusion against hand-worked values, paired intervals, refusal of an unexpected archive, vector caching, and a full run through real LlamaIndex (skipped if `llama-index` is not installed).
- `tests/test_near_dup.py`: distractors contain no gold evidence, construction is deterministic, and recall must drop monotonically as copies are added (frozen floor/ceiling).
- `tests/test_mitigations.py`: filter and MMR behaviour on fixed rankings, no recall cost on the clean corpus, and a guard on the finding that filtering helps harmless copies and hurts corrupted ones.
- `tests/test_judge.py`: kappa against known values, stubbed LLM-judge parsing, the frozen lexical-judge baseline, per-kind counts, and a guard that AI-drafted labels cannot enter kappa or the calibration.
- `tests/test_calibrate.py`: the published worked example, exact interval coverage, the label planner against brute force, and CLI argument checks.
- `tests/test_grounding.py`: refusal detection, ablation slices and scoring with stub LLMs, plus checks against real LlamaIndex that the grounding rules reach both the first and the refine LLM calls (skipped if `llama-index` is not installed).
- `tests/test_decode.py`: the same sentence in several encodings gives the same text, valid UTF-8 is never changed, and binary data or unknown encodings are refused.
- `tests/test_ingest.py`: idempotent sync and removal logic against an in-memory fake index, plus integration tests against real LlamaIndex with a mock embedding model (no API calls). They check that a deleted file's text is gone from the saved files, including when embedding fails, that an empty `data/` never wipes the index, that files without usable text are reported and not indexed, and that text garbled by older versions is repaired. The integration tests are skipped if `llama-index` is not installed.
- `tests/test_api.py`: FastAPI endpoint tests with `app.rag` stubbed (no OpenAI calls). They cover request validation (`question` must be 1–2000 chars, `top_k` must be 1–20), upload path-traversal hardening (client filenames are reduced to a bare basename, and dotfiles are rejected), all-or-nothing batch validation (one bad file means nothing is written), the document list and delete routes, and the 503 when `data/` is unexpectedly empty. If `fastapi`/`httpx` are missing, these tests are skipped.
- `tests/test_concurrency.py`: `/health` answers while each slow route is held open, queries use the old version of a file until the new one is embedded, simultaneous first queries build the index once, and searches running during updates never see half of a change. Threads are held with events, not sleeps. Skipped if `fastapi` or `llama-index` is not installed.
- `tests/test_ui_xss.py`: a hostile file name and passage are shown as text in headless Chrome, upload problems are shown per file, and the Content Security Policy blocks injected markup. The browser tests are skipped if Chrome/Chromium is not installed; set `CHROME_BIN` to choose a binary.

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

### Local access

`run.sh` listens on 127.0.0.1. The API accepts only `localhost` and `127.0.0.1`
as hostnames (other hosts return 400). Open the UI and API on the same
scheme, host and port. Before reading an upload, processing a query or deleting
a document, the server returns 403 if a supplied `Origin` differs or
`Sec-Fetch-Site` indicates a different origin, even on another localhost port.

**There is no authentication.** Anyone who can reach the server directly
can still read, replace or delete documents and trigger paid queries.
Clients such as curl can omit both browser headers. Keep the server private.

## Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Used for the LLM and embeddings. |

## Status

Learning/demo project.
