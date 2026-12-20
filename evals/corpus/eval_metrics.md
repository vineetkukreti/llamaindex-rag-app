# Evaluating retrieval

Recall at k measures whether the evidence needed to answer appears anywhere in the top k results. Mean reciprocal rank (MRR) rewards placing the first relevant result near the top; a relevant hit at rank 2 scores 0.5.

Faithfulness checks that every claim in the answer is supported by the retrieved context. It is usually scored by an LLM judge, so judge agreement with human labels should be reported, for example with Cohen's kappa.

A good system should abstain when the corpus does not contain the answer instead of guessing.

| Embedding model | Dimensions | Price per 1M tokens |
|---|---|---|
| text-embedding-3-small | 1536 | $0.02 |
| text-embedding-3-large | 3072 | $0.13 |
