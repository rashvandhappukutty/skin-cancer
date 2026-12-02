# AGENT 4 — RAG Knowledge Base Engineer

- **Agent Name**: `rag_ingestion_engineer`
- **Owner Scope**: Clinical PDF/HTML ingestion, noise removal, 150–250 word chunking with 30-word overlap, provenance & corpus manifest generation.
- **Deliverables**: `rag/ingestion.py`, `rag/chunking.py`, `data/knowledge.jsonl`, `data/corpus_manifest.json`
- **Dependencies**: `architecture_report.md` (Agent 1), verified clinician-reviewed source documents (NICE NG14, NCI Melanoma PDQ, AAD guidance).
- **Rules**:
  - Preserve page and section references and strip headers/nav boilerplate.
  - Generate deterministic IDs (`D01-P03-C02`).
  - Verify source versions and permissions before indexing; never fabricate clinical text.
