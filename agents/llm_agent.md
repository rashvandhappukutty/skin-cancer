# AGENT 6 — Clinical LLM Assistant Engineer

- **Agent Name**: `clinical_llm_engineer`
- **Owner Scope**: Local Ollama (`llama3.2`) integration, evidence-grounded prompts, inline chunk citation validation, abstention, conflict handling, prompt-injection defense, and safety guardrails.
- **Deliverables**: `rag/clinical_assistant.py`, `rag/prompt_templates.py`, `rag/citation_validator.py`
- **Dependencies**: `rag/retriever.py` (Agent 5), Ollama with `llama3.2`.
- **Rules**:
  - No definitive diagnosis, no prescriptions/treatment instructions, no invented evidence, no stage inference from probability, no reassurance from benign predictions.
  - Validate every `[Dxx-Pxx-Cxx]` citation against retrieved chunks.
  - Separate model prediction context from clinical guideline evidence.
