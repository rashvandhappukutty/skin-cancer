# SKIN-FUSE Net — Preservation Audit & Additive Integration Report (`PRESERVATION_REPORT.md`)

**Date**: 2026-12-02  
**Source of Truth**: `skin-cancer-main.zip` (49 ZIP entries / 37 tracked files, matching `git HEAD` commit `a211696`)  
**Status**: **AUDIT COMPLETE — AWAITING USER APPROVAL BEFORE STRUCTURAL OR CODE CHANGES**

---

## 1. Repository Preservation Audit (`skin-cancer-main.zip` vs. Current Workspace)

### 1.1 Untouched Original Files (100% Identical to `skin-cancer-main.zip`)
- **Frontend**:
  - `frontend/src/App.jsx`, `frontend/src/main.jsx`, `frontend/src/index.css`
  - `frontend/src/components/Navbar.jsx`, `frontend/src/components/Footer.jsx`
  - `frontend/src/components/sections/HeroSection.jsx`, `PhaseOverview.jsx`, `PhaseOne.jsx`, `PhaseTwo.jsx`, `PhaseThree.jsx`, `PhaseFour.jsx`, `PhaseFive.jsx`, `MethodologySection.jsx`
  - `frontend/src/components/demo/InteractiveDemo.jsx`, `frontend/src/components/demo/GradCamMockup.jsx`
  - `frontend/index.html`, `frontend/package.json`, `frontend/package-lock.json`, `frontend/vite.config.js`, `frontend/eslint.config.js`, `frontend/public/*`
- **Backend**:
  - `backend/database.py`
  - `backend/model/model_arch.py` (`SkinFuseNet`, `HierarchicalAttentionFusion`, `metadata_dim=15`)
  - `backend/model/pipeline.py`
  - `backend/preprocessing/utils.py`
  - `backend/tests/test_api.py`
  - `backend/create_dummy_img.py`, `backend/requirements.txt`, `backend/.env`, `backend/.gitignore`
  - `backend/attention/`, `backend/fusion/` (original empty directories)
- **Root**: `.gitignore`, `lesion.jpg`

### 1.2 Previously Modified Tracked Files (3 files)
1. `backend/main.py` — Added `POST /rag-chat` (`+83` lines); all original routes (`/`, `/predict`, `/chatbot-input`, `/get-graphs`, `/results`) remain intact.
2. `frontend/src/components/chatbot/ChatbotWidget.jsx` — Upgraded from 4-rule keyword stub to call `POST /rag-chat` and display inline citation badges + expandable passage excerpts, keeping the floating button and panel styling.
3. `README.md` — Updated to reflect React + FastAPI + RAG local run instructions.

### 1.3 Existing Additive RAG & Governance Files in Workspace
- `rag/`: `ingestion.py`, `chunking.py`, `embedding_store.py`, `retriever.py`, `retrieval_logger.py`, `prompt_templates.py`, `citation_validator.py`, `clinical_assistant.py`, `__init__.py`
- `core/`: `config.py`, `errors.py`, `logging.py`, `__init__.py`
- `data/`: `sources.json`, `raw/D01.html` (NICE NG14), `D02.html` (NCI Melanoma PDQ), `D03.html` (AAD ABCDEs), `knowledge.jsonl` (186 chunks, `review_status="pending_review"`), `corpus_manifest.json`, `embeddings.npz`
- `tests/`: `conftest.py`, `test_core.py`, `test_chunking.py`, `test_citation_validator.py`, `test_clinical_assistant.py`, `test_retrieval.py`, `test_integration_rag.py`, `test_backend_rag_endpoint.py`
- `agents/`: `orchestrator.md`, `ingestion_agent.md`, `retrieval_agent.md`, `llm_agent.md`, `evaluation_agent.md`, `documentation_agent.md`
- Root config/docs: `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`, `.env.example`, `CLEANUP_REPORT.md`, `docs/SKIN_FUSE_Developer_Manual.extracted.txt`

---

## 2. ML & Explainability Inspection Findings (Section 6 Disclosure)

Direct code inspection confirms the following limitations in the original `skin-cancer-main.zip` ML stack:
1. **Simulated Inference (`backend/model/pipeline.py`)**: Does not import PyTorch or `SkinFuseNet` from `backend/model/model_arch.py`; `run_phase_iv()` returns `random.uniform(0.75, 0.98)` and fixed `0.65 / 0.35` attention weights.
2. **Simulated Heatmap (`backend/main.py` lines 95–112)**: Generates an OpenCV overlay via grayscale inversion + `GaussianBlur((51, 51))` + `COLORMAP_JET`, not convolutional gradient-based Grad-CAM.
3. **Hardcoded Groq Prompt (`backend/main.py` lines 115–127)**: Instructs Groq `llama-3.3-70b-versatile` with fixed findings and `"Cancerous (Stage [Estimate Stage])"` without real model scores or clinical guidelines.
4. **Missing Trained Assets**: No `.pth` / `.pt` / `.ckpt` checkpoint, no verified 15-feature metadata schema/scaler, and no calibrated decision threshold exist in `skin-cancer-main.zip` or the workspace.

**Policy**: Actual trained-model inference and real ConvNeXt Grad-CAM remain **PENDING** until trained checkpoints and verified metadata preprocessing artifacts are supplied. Existing `/predict` is preserved for API compatibility and must **never** be represented as clinically validated or genuine trained-model output.

---

## 3. Gaps vs. Requested Additive Architecture (Proposed Changes Requiring Approval)

### 3.1 Backend Package Layout & Additive Endpoints (Section 4)
- **Current state**: RAG modules live in root `rag/` (with `rag/embedding_store.py`) and `backend/main.py` exposes `POST /rag-chat`.
- **Proposed additive alignment**:
  1. Place/organize the RAG package under `backend/rag/` (`ingestion.py`, `chunking.py`, `embeddings.py`, `retriever.py`, `clinical_assistant.py`, `citation_validator.py`, plus `retrieval_logger.py`), or expose clean `backend/rag/` modules importing/migrating cleanly without duplicating logic (removing root `rag/` duplicate once tests point to `backend/rag/`).
  2. Add the requested endpoints to `backend/main.py` (keeping `/`, `/predict`, `/chatbot-input`, `/get-graphs`, `/results`, and optionally keeping `/rag-chat` as a thin alias):
     - `POST /clinical-chat` — Grounded RAG answer (with optional `prediction_context`, `rag_enabled`, `top_k`, `threshold`), inline citations, safety flags, and trace ID.
     - `POST /clinical-chat/retrieve` — Direct clinical knowledge-base search returning ranked passages, similarity scores, and corpus metadata.
     - `GET /clinical-chat/trace` — Retrieve recent retrieval/conversation trace records (by `trace_id` or recent list from `logs/retrieval/`).

### 3.2 Existing Floating Chatbot Enhancement (Sections 2 & 5)
- **Current state**: `ChatbotWidget.jsx` posts to `/rag-chat` and shows basic text + citations + excerpt drawer.
- **Proposed modular upgrade under `frontend/src/components/chatbot/`** (preserving floating button, panel theme, and all other `frontend/` sections):
  - `ChatbotWidget.jsx` — Floating container, state management, optional prediction context listener, Clear conversation, Export conversation + trace JSON button, research-only disclaimer banner.
  - `ChatMessage.jsx` — Markdown rendering (`react-markdown`), message timestamps, inline citation badges, abstention/safety indicators, error states.
  - `EvidencePanel.jsx` — Expandable evidence panel showing ranked passages, similarity scores, source title, page/section, review status, and official links.
  - `TypingIndicator.jsx` — Clean animated typing indicator while awaiting retrieval/LLM response.
  - `ChatHistory.jsx` — Retrieval history viewer inside the widget drawer allowing inspection of past queries, similarity scores, and trace IDs.
- **Optional Prediction Context Wiring**: Emit a lightweight `window.dispatchEvent(new CustomEvent('skinfuse:prediction', ...))` in `InteractiveDemo.jsx` (1–2 lines, zero visual/layout change) so `ChatbotWidget.jsx` can optionally attach the latest prediction context with an explicit user toggle (*"Include latest demo result as context (research only)"*), clearly separating classifier output from retrieved clinical evidence.

### 3.3 Multi-Agent & Documentation Alignment (Sections 3 & 8)
- Restore the 4 preservation-aligned agent specs under `agents/` (`architecture_agent.md`, `ml_agent.md`, `explainability_agent.md`, `ui_agent.md`) so all 9 agents + Master Orchestrator exist with strict preservation rules.
- Create and maintain root tracking files required by Section 8:
  - `CHANGELOG.md`
  - `PROJECT_STATUS.md`
  - `FILE_MODIFICATION_LOG.md`

---

## 4. Approval Requested Before Proceeding

Please confirm you approve the following non-destructive structural/additive steps:
1. Moving/consolidating the RAG backend from root `rag/` into `backend/rag/` (matching §4: `ingestion.py`, `chunking.py`, `embeddings.py`, `retriever.py`, `clinical_assistant.py`, `citation_validator.py`) and adding `POST /clinical-chat`, `POST /clinical-chat/retrieve`, `GET /clinical-chat/trace` to `backend/main.py`.
2. Adding modular chatbot subcomponents (`ChatMessage.jsx`, `EvidencePanel.jsx`, `TypingIndicator.jsx`, `ChatHistory.jsx`) under `frontend/src/components/chatbot/` and upgrading `ChatbotWidget.jsx` (plus a minimal `CustomEvent` hook in `InteractiveDemo.jsx` if you want optional prediction context from the demo).
3. Creating `CHANGELOG.md`, `PROJECT_STATUS.md`, `FILE_MODIFICATION_LOG.md` and aligning the 9 agent specs in `agents/`.
