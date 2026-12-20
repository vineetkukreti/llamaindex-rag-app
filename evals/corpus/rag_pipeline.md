# The RAG pipeline

Ingestion loads raw files and splits them into nodes. Chunk size controls how much text each node holds; smaller chunks give more precise retrieval but can cut an answer in half, while larger chunks keep context but dilute the embedding. A chunk overlap of 10 to 20 percent is a common starting point.

Indexing turns each node into an embedding vector and stores it in a vector store. The default in-memory store persists to a local directory as JSON files such as docstore.json.

Retrieval embeds the user question and returns the top-k most similar nodes by cosine similarity. Hybrid retrieval combines dense vectors with a sparse keyword method such as BM25, which helps for rare terms, product codes and exact names.

Reranking reorders the retrieved nodes with a cross-encoder before synthesis. It improves precision at the cost of extra latency per query.

Synthesis passes the retrieved context and the question to the LLM. The compact response mode packs as many chunks as fit into each prompt to reduce the number of LLM calls.
