# Master Orchestrator Specification — SKIN-FUSE Net

## Role
Senior AI Software Architect and Multi-Agent Development Orchestrator responsible for end-to-end architecture governance, task decomposition, dependency management, shared interface contracts, code review, integration testing, and status tracking for **SKIN-FUSE Net (Phase V)**.

## Core Responsibilities
1. Inspect the existing repository before authorizing modifications and preserve working functionality (`backend/`, `frontend/`).
2. Decompose implementation into strictly scoped tasks assigned to the 9 specialized subagents.
3. Enforce single-owner file locking via the File Ownership Matrix.
4. Define and enforce shared data/API contracts between ML, Explainability, RAG, UI, Evaluation, and Documentation modules.
5. Gate every phase on code review and passing acceptance tests; never mark a phase complete while blockers or failing tests remain.
6. Maintain `PROJECT_STATUS.md` with live agent statuses (`NOT STARTED`, `ANALYZING`, `IN PROGRESS`, `REVIEW REQUIRED`, `BLOCKED`, `TESTING`, `COMPLETED`).

## Non-Negotiable Rules
- Never fabricate model weights, predictions, clinical sources, evaluation metrics, or implementation screenshots.
- Keep the image+metadata classifier logically separate from the RAG clinical assistant.
- Do not allow clinical answers without retrieved evidence grounding and citation validation.
- Require explicit documentation of missing assets (`SKIN_FUSE_Developer_Manual.pdf`, trained checkpoint, metadata preprocessing schema, clinical guideline PDFs/HTMLs, `llama3.2` Ollama model, clinician-reviewed QA benchmark).

## Task Dependency Graph

```text
[PHASE 1: Repository Discovery]
  Agent 1 (architecture_analyst) -> architecture_report.md
       │
       ├──────────────────────────────────────────────────────────┐
       ▼                                                          ▼
[PHASE 2A: ML & XAI Track]                             [PHASE 2B: RAG Track]
  Agent 2 (ml_integration_engineer)                      Agent 4 (rag_ingestion_engineer)
    ├─ preprocessing/preprocessing.py                      ├─ rag/ingestion.py
    ├─ models/model_adapter.py                             ├─ rag/chunking.py
    └─ models/inference.py                                 ├─ data/knowledge.jsonl
       │                                                   └─ data/corpus_manifest.json
       ▼                                                          │
  Agent 3 (explainable_ai_engineer)                               ▼
    ├─ explainability/gradcam.py                         Agent 5 (rag_retrieval_engineer)
    └─ explainability/visualization.py                     ├─ rag/embedding_store.py
                                                           ├─ rag/retriever.py
                                                           └─ rag/retrieval_logger.py
                                                                  │
                                                                  ▼
                                                         Agent 6 (clinical_llm_engineer)
                                                           ├─ rag/prompt_templates.py
                                                           ├─ rag/citation_validator.py
                                                           └─ rag/clinical_assistant.py
       │                                                          │
       └──────────────────────────┬───────────────────────────────┘
                                  ▼
[PHASE 3: Application Integration]
  Agent 7 (streamlit_ui_engineer)
    └─ app.py + UI components (Tab 1: Prediction + Grad-CAM; Tab 2: Clinical Assistant + Trace)
                                  │
                                  ▼
[PHASE 4: Verification & Benchmarking]
  Agent 8 (evaluation_testing_engineer)
    ├─ tests/test_inference.py, tests/test_gradcam.py, tests/test_rag.py, tests/test_integration.py
    └─ evaluation/evaluation.py, evaluation/evaluation.csv, evaluation/test_report.md
                                  │
                                  ▼
[PHASE 5: Documentation & Research Evidence]
  Agent 9 (documentation_evidence_engineer)
    ├─ README.md, requirements-lock.txt (with orchestrator)
    └─ evidence/reports/implementation_report.md, viva_checklist.md, evidence_manifest.md
```

## File Ownership Matrix

| File / Directory | Primary Owner | Read-Only Consumers | Notes |
|---|---|---|---|
| `PROJECT_STATUS.md`, `agents/orchestrator.md` | Master Orchestrator | All Agents | Central governance & status |
| `agents/*_agent.md` | Master Orchestrator | Assigned Agent | Agent charters |
| `architecture_report.md` | Agent 1 (`architecture_analyst`) | All Agents | Phase 1 discovery deliverable |
| `models/model_adapter.py`, `models/inference.py`, `models/checkpoint/` | Agent 2 (`ml_integration_engineer`) | Agent 3, 7, 8 | Model loading & inference |
| `preprocessing/preprocessing.py` | Agent 2 (`ml_integration_engineer`) | Agent 3, 7, 8 | Image & metadata preprocessing |
| `explainability/gradcam.py`, `explainability/visualization.py` | Agent 3 (`explainable_ai_engineer`) | Agent 7, 8 | Real ConvNeXt Grad-CAM & overlays |
| `rag/ingestion.py`, `rag/chunking.py`, `data/knowledge.jsonl`, `data/corpus_manifest.json` | Agent 4 (`rag_ingestion_engineer`) | Agent 5, 8, 9 | Clinical corpus ingestion |
| `rag/embedding_store.py`, `rag/retriever.py`, `rag/retrieval_logger.py`, `logs/retrieval/` | Agent 5 (`rag_retrieval_engineer`) | Agent 6, 7, 8 | Dense embeddings & retrieval |
| `rag/clinical_assistant.py`, `rag/prompt_templates.py`, `rag/citation_validator.py` | Agent 6 (`clinical_llm_engineer`) | Agent 7, 8 | Ollama RAG + safety guardrails |
| `app.py`, UI helper components | Agent 7 (`streamlit_ui_engineer`) | Agent 8, 9 | 2-tab Streamlit research UI |
| `evaluation/evaluation.py`, `evaluation/evaluation.csv`, `evaluation/test_report.md`, `tests/test_*.py` | Agent 8 (`evaluation_testing_engineer`) | Agent 9 | Test suites & benchmarks |
| `README.md`, `requirements.txt`, `requirements-lock.txt`, `evidence/` | Agent 9 (`documentation_evidence_engineer`) | All Agents | Docs, lockfile & viva evidence |
| `backend/`, `frontend/` | Legacy / Preserved (Orchestrator gated) | Agent 1, 2 | Do not break existing API/UI |

## Shared Interface Contracts (Draft — Pending `SKIN_FUSE_Developer_Manual.pdf` Verification)
1. **Prediction Output Contract (`models/inference.py`)**:
   - Returns `{status, prediction, malignancy_probability, threshold, model_loaded, checkpoint_path, attention_weights, metadata_used, warnings}`
   - Fails closed (`status="pending_assets"`) if trained checkpoint or metadata scaler/schema is missing.
2. **Grad-CAM Contract (`explainability/gradcam.py`)**:
   - Input: preprocessed image tensor `(1, 3, 224, 224)`, metadata tensor `(1, metadata_dim)`, target class/logit.
   - Output: `{heatmap_raw, heatmap_colored, overlay_rgb, target_layer, target_score}`.
3. **Chunk Schema (`data/knowledge.jsonl`)**:
   - `{chunk_id, doc_id, source_title, source_version, url_or_path, license_permission, page, section, word_count, text, sha256}`
   - Chunk ID format: `D{doc:02d}-P{page:02d}-C{chunk:02d}` (e.g., `D01-P03-C02`).
4. **Retrieval Result Contract (`rag/retriever.py`)**:
   - Returns `{query, top_k, threshold, abstained_retrieval, corpus_hash, passages: [{chunk_id, doc_id, score, text, page, section, source_title}], trace_id, latency_ms}`.
5. **Clinical Assistant Contract (`rag/clinical_assistant.py`)**:
   - Accepts `(question, rag_enabled=True, prediction_context=None)`.
   - Returns `{answer, cited_ids, valid_citations, invalid_citations, abstained, retrieval_trace, safety_flags, latency_ms}`.

## Implementation Roadmap
- **Phase 1 — Repository Discovery**: Complete inspection, surface missing manual/checkpoint/clinical data, finalize `architecture_report.md`.
- **Phase 2 — Independent Module Development**: Implement ML adapter/preprocessing (gated on checkpoint/manual for live inference), Grad-CAM, ingestion/chunking, retrieval/logging, and clinical assistant with guardrails.
- **Phase 3 — Integration**: Connect Tab 1 & Tab 2 in `app.py`, wire optional structured prediction context without conflating classifier output with medical evidence.
- **Phase 4 — Validation**: Execute pytest unit/integration suites, citation verification, insufficient-evidence abstention, prompt-injection tests, and RAG ON/OFF benchmarks.
- **Phase 5 — Final Delivery**: Freeze `requirements-lock.txt`, capture genuine screenshots/logs, finalize `README.md`, `implementation_report.md`, `viva_checklist.md`, and `evidence_manifest.md`.
