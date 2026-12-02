# SKIN-FUSE Net — Repository Cleanup & Structure Restoration Audit (`CLEANUP_REPORT.md`)

**Date**: 2026-12-02  
**Baseline Compared Against**: Original repository commit `a211696` (`git ls-tree -r --name-only HEAD`, 37 tracked files, equivalent to `skin-cancer-main`)  
**Status**: **AWAITING USER APPROVAL — NO FILES HAVE BEEN DELETED OR MODIFIED YET**

---

## 1. Executive Summary

During Phase V multi-agent development, a **parallel standalone Streamlit application** (`app.py`, `ui/`), **parallel ML/preprocessing/XAI modules** (`models/`, `preprocessing/`, `explainability/`), and extensive handover/evaluation artifacts (`docs/`, `evaluation/`, `evidence/`, 10 files in `agents/`) were added alongside the original React + FastAPI repository.

To restore the repository to:

> **Original SKIN-FUSE Net Website (`frontend/`) + Original ML Pipeline (`backend/`) + One Enhanced Existing Chatbot (`ChatbotWidget.jsx`) + Minimal RAG Backend (`rag/` + `data/`)**

this report classifies every tracked and untracked file in `D:\ganapathi sir` based on git baseline comparison and static import verification (`Select-String` across `rag/` and `core/`).

---

## 2. Original Files (37 Tracked Files + Original Env/Dirs — PRESERVE 100%)

All original files from `git HEAD` (`a211696`) plus `backend/.env` are preserved untouched:

### Root
- `.gitignore`
- `lesion.jpg`
- `README.md` *(Note: currently modified `M README.md` by Phase V Streamlit docs; proposed action: `git checkout -- README.md` or update minimally for FastAPI + React + RAG after approval)*

### `backend/`
- `backend/.env` *(original untracked/gitignored config)*
- `backend/.gitignore`
- `backend/create_dummy_img.py`
- `backend/database.py`
- `backend/main.py` *(will only receive the new RAG endpoint after approval)*
- `backend/requirements.txt`
- `backend/model/model_arch.py`
- `backend/model/pipeline.py`
- `backend/preprocessing/utils.py`
- `backend/tests/test_api.py`
- `backend/attention/` *(original empty directory — preserved)*
- `backend/fusion/` *(original empty directory — preserved)*

### `frontend/`
- `frontend/.gitignore`, `frontend/README.md`, `frontend/eslint.config.js`, `frontend/index.html`, `frontend/package.json`, `frontend/package-lock.json`, `frontend/vite.config.js`
- `frontend/public/favicon.svg`, `frontend/public/icons.svg`
- `frontend/src/App.jsx`, `frontend/src/index.css`, `frontend/src/main.jsx`
- `frontend/src/components/Footer.jsx`, `frontend/src/components/Navbar.jsx`
- `frontend/src/components/chatbot/ChatbotWidget.jsx` *(will be enhanced in place to connect to the FastAPI RAG endpoint after approval)*
- `frontend/src/components/demo/GradCamMockup.jsx`, `frontend/src/components/demo/InteractiveDemo.jsx`
- `frontend/src/components/sections/HeroSection.jsx`, `MethodologySection.jsx`, `PhaseOverview.jsx`, `PhaseOne.jsx`, `PhaseTwo.jsx`, `PhaseThree.jsx`, `PhaseFour.jsx`, `PhaseFive.jsx`
- `frontend/dist/` and `frontend/node_modules/`

---

## 3. Essential New Files to RETAIN (Minimal RAG Chatbot Stack)

### 3.1 Minimal RAG Backend (`rag/`)
- `rag/__init__.py`
- `rag/ingestion.py` — Official PDF/HTML clinical guidance ingestion (`python -m rag.ingestion`).
- `rag/chunking.py` — Deterministic 150–250 word chunking (`chunk_text`, `clean_extracted_text`), imported by `rag/ingestion.py`.
- `rag/embedding_store.py` — `all-MiniLM-L6-v2` embeddings + `data/embeddings.npz` cache, imported by `rag/retriever.py`.
- `rag/retriever.py` — Cosine similarity top-k retrieval, imported by `rag/clinical_assistant.py`.
- `rag/retrieval_logger.py` — Trace logging to `logs/retrieval/`, dynamically imported by `rag/retriever.py` (line 228).
- `rag/prompt_templates.py` — Evidence-grounded prompts & prompt-injection defense, imported by `rag/clinical_assistant.py`.
- `rag/citation_validator.py` — Inline `[Dxx-Pxx-Cxx]` validation, imported by `rag/clinical_assistant.py`.
- `rag/clinical_assistant.py` — Ollama `llama3.2` orchestration, abstention, safety flags (called by the new FastAPI RAG endpoint).

### 3.2 Shared Runtime Dependency (`core/`) — REQUIRED by `rag/`
Dependency check showed 6 of 8 `rag/*.py` files import `core`:
- `core/__init__.py`
- `core/config.py`
- `core/errors.py`
- `core/logging.py`  
*(Keeping `core/` avoids rewriting imports across the entire `rag/` package; alternatively, if you want `core/` removed too, its config/errors can be folded into `rag/` in a small follow-up step.)*

### 3.3 Clinical Knowledge Corpus (`data/`)
- `data/sources.json` — Official candidate source metadata (`D01` NICE NG14, `D02` NCI PDQ, `D03` AAD ABCDEs).
- `data/raw/D01.html`, `data/raw/D02.html`, `data/raw/D03.html` — Fetched raw clinical pages.
- `data/knowledge.jsonl` — 186 extracted chunks (`review_status="pending_review"`).
- `data/corpus_manifest.json` — Corpus provenance & SHA-256 hash.
- `data/embeddings.npz` — Precomputed normalized embeddings cache.

### 3.4 RAG Tests & Minimal Environment Files
- `pyproject.toml` — Configures `pytest` `pythonpath = ["."]` and markers (`requires_corpus`, `requires_ollama`).
- `tests/__init__.py`, `tests/conftest.py` *(or cleaned of `ToyCNN`/image fixtures if ML tests are removed)*
- `tests/test_core.py`, `tests/test_chunking.py`, `tests/test_citation_validator.py`, `tests/test_clinical_assistant.py`, `tests/test_retrieval.py`, `tests/test_integration_rag.py`
- `requirements.txt` & `requirements-lock.txt` *(needed so RAG dependencies `sentence-transformers`, `pypdf`, `beautifulsoup4`, `requests`, `pytest` remain documented outside `backend/requirements.txt` — or can be merged into `backend/requirements.txt` if preferred)*.

### 3.5 Essential Agents (`agents/`)
Per Section 6 (*"Keep the Master Orchestrator and the necessary development agents"*):
- `agents/orchestrator.md`
- `agents/ingestion_agent.md`
- `agents/retrieval_agent.md`
- `agents/llm_agent.md`
- `agents/evaluation_agent.md`
- `agents/documentation_agent.md`

---

## 4. Duplicate, Unused, and Redundant Additions (PROPOSED DELETIONS)

### 4.1 Duplicate Separate Frontend (`app.py` + `ui/`) — 5 files
Duplicates the existing React frontend (`frontend/`), violating *"Do not create a separate frontend application"*:
- `app.py` (19,481 bytes)
- `ui/__init__.py`
- `ui/components.py` (46,207 bytes)
- `ui/services.py` (49,986 bytes)
- `ui/theme.py` (11,009 bytes)

### 4.2 Parallel / Duplicate ML, Preprocessing & Grad-CAM Stack (`models/`, `preprocessing/`, `explainability/`) — 10 files
Parallel re-implementation outside `backend/` (no checkpoint exists, and user requested keeping the original ML pipeline intact and only adding the RAG chatbot):
- `models/__init__.py`, `models/model_adapter.py`, `models/inference.py`, `models/checkpoint/README.md` (and empty `models/checkpoint/`)
- `preprocessing/__init__.py`, `preprocessing/preprocessing.py`
- `explainability/__init__.py`, `explainability/gradcam.py`, `explainability/visualization.py`

### 4.3 Tests Coupled Only to Deleted Parallel Modules (`tests/`) — 4 files
- `tests/test_ui_smoke.py` *(tests `app.py`)*
- `tests/test_gradcam.py` *(tests `explainability/`)*
- `tests/test_inference_failclosed.py` *(tests `models/`)*
- `tests/test_preprocessing.py` *(tests `preprocessing/`)*

### 4.4 Unused Evaluation, Evidence Traces & Temporary Logs — 11 files
- `evaluation/__init__.py`, `evaluation/evaluation.py`, `evaluation/qa_benchmark.template.csv`, `evaluation/test_report.md` *(blocked without QA benchmark; unused by runtime chatbot)*
- `evidence/traces/trace_Q01.json`, `evidence/traces/trace_Q05_rag_off.json`, `evidence/traces/trace_Q05_rag_on.json`, `evidence/traces/trace_Q11_abstention.json`
- `logs/skinfuse.log`, `logs/retrieval/2026-11-30.jsonl`, `logs/retrieval/2026-12-02.jsonl` *(temporary runtime logs from test runs; `logs/retrieval/` directory is recreated automatically at runtime by `rag/retrieval_logger.py`)*

### 4.5 Redundant Documentation, Audit Reports & Agent Specs — 29 files
- Root handover reports: `architecture_report.md`, `PROJECT_STATUS.md`
- `docs/`: `ASSET_INVENTORY.md`, `CHANGE_LOG.md`, `EVIDENCE_MANIFEST.md`, `IMPLEMENTATION_REPORT.md`, `INTERFACE_CONTRACTS.md`, `MODULE_DEPENDENCY_MAP.md`, `PHASE2_EXECUTION_PLAN.md`, `VIVA_CHECKLIST.md`
- `docs/reports/`: `agent_1_architecture.md`, `agent_2_ml.md`, `agent_3_explainability.md`, `agent_4_ingestion.md`, `agent_6_llm.md`, `agent_7_ui.md`, `agent_8_evaluation.md`, `agent_9_documentation.md`
- Redundant agent charters (`agents/`): `agents/architecture_agent.md`, `agents/ml_agent.md`, `agents/explainability_agent.md`, `agents/ui_agent.md`
- Also terminate the corresponding idle subagent sessions for those redundant roles (`architecture_analyst`, `ml_integration_engineer`, `explainable_ai_engineer`, `streamlit_ui_engineer`) upon approval.

### 4.6 Items Marked UNCERTAIN (Kept Unless You Confirm Deletion)
1. **`docs/SKIN_FUSE_Developer_Manual.extracted.txt`** (20,144 bytes): Extracted text reference of `SKIN_FUSE_Developer_Manual.pdf`. Keep if you want the text spec in repo, or delete if you have the original PDF elsewhere.
2. **`.env.example`**: Documents optional env vars (`OLLAMA_HOST`, `SKINFUSE_OLLAMA_MODEL`, `SKINFUSE_SIMILARITY_THRESHOLD`). Harmless and helpful, or can be removed if `backend/.env` is preferred.
3. **`README.md` (`M README.md`)**: Currently holds the Phase V Streamlit README. Upon approval, recommend restoring the original `README.md` (`git checkout -- README.md`) or replacing it with a concise README covering the original React+FastAPI app plus the RAG chatbot.
4. **`requirements.txt` / `requirements-lock.txt`**: Currently includes `streamlit` (no longer needed once `app.py` is deleted). Can either be trimmed to RAG dependencies or merged into `backend/requirements.txt`.

---

## 5. Planned Integration After Cleanup Approval

Once you approve the deletions above, we will complete the minimal integration into your original app:
1. Create a Git checkpoint/tag before deleting any files.
2. Delete only the approved unnecessary files (never touching original `backend/` or `frontend/` files).
3. Add a RAG chatbot endpoint (e.g. `POST /rag-chat`) to `backend/main.py` using `rag.clinical_assistant.ClinicalAssistant` (preserving all existing endpoints `/`, `/predict`, `/chatbot-input`, `/get-graphs`, `/results`).
4. Enhance `frontend/src/components/chatbot/ChatbotWidget.jsx` to call the new FastAPI RAG endpoint and display grounded answers + inline citations + optional collapsible source passages, keeping the exact existing widget layout and visual styling.
5. Run `npm.cmd run build` (frontend) and `pytest` (RAG + backend tests) and verify the original site works cleanly.

---

**Awaiting your explicit approval to proceed with the deletions above (and confirmation on the 4 uncertain items in §4.6).**
