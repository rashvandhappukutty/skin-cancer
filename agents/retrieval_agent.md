# AGENT 5 — RAG Retrieval Engineer

- **Agent Name**: `rag_retrieval_engineer`
- **Owner Scope**: `all-MiniLM-L6-v2` embeddings, L2 normalization, cosine similarity top-k (`k=4`), dev-tuned similarity threshold, corpus-change reindexing, retrieval tracing.
- **Deliverables**: `rag/embedding_store.py`, `rag/retriever.py`, `rag/retrieval_logger.py`
- **Dependencies**: `data/knowledge.jsonl`, `data/corpus_manifest.json` (Agent 4).
- **Rules**:
  - Normalize embeddings and compute exact cosine similarity.
  - Rebuild embedding index automatically when `corpus_manifest.json` / corpus hash changes.
  - Log full retrieval traces to `logs/retrieval/`.
