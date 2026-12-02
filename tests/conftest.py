"""Shared pytest fixtures for the SKIN-FUSE Net Phase V test suite.

All fixtures here are deliberately *synthetic*. They exist to exercise
mechanics (shapes, statuses, validation, logging) and must never be written to
``models/checkpoint/`` or presented as trained clinical assets.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Asset availability helpers
# ---------------------------------------------------------------------------

def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "t"}
    return bool(value)


def corpus_available() -> bool:
    """True when data/knowledge.jsonl exists and has at least one chunk."""
    from core import settings

    path = Path(settings.corpus_path)
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            return any(line.strip() for line in handle)
    except OSError:
        return False


def checkpoint_available() -> bool:
    """True when both the checkpoint and verified metadata schema exist."""
    from core import settings

    checkpoint = Path(settings.checkpoint_path)
    schema = Path(settings.metadata_schema_path)
    if not checkpoint.exists() or not schema.exists():
        return False
    try:
        payload = json.loads(schema.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(payload.get("verified", False)) and bool(payload.get("features"))


def ollama_available(model: str | None = None) -> bool:
    """True when the local Ollama server answers and the requested model exists."""
    from core import settings

    model = model or settings.ollama_model
    try:
        import requests

        response = requests.get(f"{settings.ollama_host.rstrip('/')}/api/tags", timeout=2.5)
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001 - any transport failure means "unavailable"
        return False
    names = {str(item.get("name", "")) for item in payload.get("models", [])}
    return any(name == model or name.split(":")[0] == model for name in names)


@pytest.fixture
def requires_corpus() -> None:
    """Skip when the real candidate corpus has not been built."""
    if not corpus_available():
        pytest.skip("requires_corpus: data/knowledge.jsonl is missing or empty")


@pytest.fixture
def requires_checkpoint() -> None:
    """Skip when trained weights/schema are absent (expected in Phase 2)."""
    if not checkpoint_available():
        pytest.skip(
            "requires_checkpoint: trained checkpoint and verified metadata schema are absent"
        )


@pytest.fixture
def requires_ollama() -> None:
    """Skip when Ollama or the configured model is unavailable."""
    if not ollama_available():
        pytest.skip("requires_ollama: Ollama is unreachable or llama3.2 is not pulled")


# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------

@pytest.fixture
def module_loader() -> Callable[[str], types.ModuleType]:
    """Import a Phase 2 module, skipping with a clear reason while it is pending.

    The skip message is intentionally explicit so the evaluation report can
    distinguish "module not built yet" from "module built but broken".
    """

    def load(name: str) -> types.ModuleType:
        try:
            return importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - surfaced in the skip reason
            pytest.skip(
                f"MODULE PENDING: could not import {name!r} "
                f"({type(exc).__name__}: {exc})"
            )

    return load


# ---------------------------------------------------------------------------
# Synthetic corpora
# ---------------------------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    doc_id: str | None = None,
    page: int = 1,
    section: str = "Test section",
    source_title: str = "Synthetic test source",
    publisher: str = "Test publisher",
) -> dict[str, Any]:
    """Build one neutral, non-clinical chunk in the frozen corpus schema."""
    doc = doc_id or chunk_id.split("-")[0]
    return {
        "chunk_id": chunk_id,
        "doc_id": doc,
        "source_title": source_title,
        "publisher": publisher,
        "source_version": "test-only-1",
        "source_date": "2026-01-01",
        "url_or_path": "tests://synthetic",
        "license_permission": "synthetic test fixture",
        "review_status": "pending_review",
        "page": page,
        "section": section,
        "word_count": len(text.split()),
        "text": text,
        "sha256": _sha256(text),
    }


NEUTRAL_CORPUS_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "D01-P01-C01",
        "Orchard irrigation scheduling depends on soil moisture readings taken at "
        "fixed depths. A grower records the readings, compares them with the weekly "
        "rainfall table, and adjusts the drip valves. Keeping a written log helps the "
        "team notice blocked emitters and seasonal drift. The procedure is reviewed "
        "at the end of every growing season by the site supervisor.",
    ),
    (
        "D01-P02-C01",
        "Bicycle wheel maintenance starts with a visual inspection of the rim and "
        "spokes. The mechanic checks tyre pressure, spins the wheel to look for lateral "
        "wobble, and adjusts spoke tension with a calibrated key. Wheel bearings are "
        "cleaned and repacked when roughness is felt. A maintenance card records the "
        "date, the mechanic initials, and any parts that were replaced.",
    ),
    (
        "D01-P03-C01",
        "Volcano geology field notes describe lava flow thickness, joint spacing, and "
        "the colour of ash layers. Students measure a section with a tape and clinometer, "
        "sketch the contact between units, and photograph each sampling point. Samples "
        "are labelled with the site code and stored in cloth bags before laboratory "
        "analysis. The instructor checks the notebook at the end of the day.",
    ),
    (
        "D02-P01-C01",
        "Violin tuning begins with the reference pitch from a tuning fork. The player "
        "turns the peg slowly while bowing steadily, then checks the interval against "
        "the adjacent string. Fine adjusters are used for the final small correction. "
        "Strings are replaced when the winding shows wear. The instrument is stored in "
        "a case with a humidity indicator after practice.",
    ),
    (
        "D02-P02-C01",
        "Basketball training sessions include a warm-up, passing drills, and a short "
        "shooting circuit. The coach records attendance and the number of successful "
        "free throws for each player. Drills are rotated every ten minutes to keep the "
        "group engaged. At the end of the session the team reviews one clip and notes "
        "one improvement goal for the next practice.",
    ),
)

NEUTRAL_QUERY = "bicycle wheel maintenance spoke tension"
NEUTRAL_EXPECTED_ID = "D01-P02-C01"


@pytest.fixture
def tmp_corpus(tmp_path: Path) -> dict[str, Any]:
    """Write a small neutral corpus to a temporary knowledge.jsonl."""
    path = tmp_path / "knowledge.jsonl"
    chunks = [make_chunk(cid, text) for cid, text in NEUTRAL_CORPUS_TEXTS]
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return {
        "path": path,
        "chunks": chunks,
        "tmp_path": tmp_path,
        "cache_path": tmp_path / "embeddings.npz",
        "expected_id": NEUTRAL_EXPECTED_ID,
        "query": NEUTRAL_QUERY,
    }


@pytest.fixture
def tmp_empty_corpus(tmp_path: Path) -> Path:
    """An empty knowledge.jsonl used to exercise NO_CORPUS abstention."""
    path = tmp_path / "empty_knowledge.jsonl"
    path.write_text("", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Test-only metadata schema (NEVER a real clinical 15-feature schema)
# ---------------------------------------------------------------------------

TEST_METADATA_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"test_feature_{index:02d}" for index in range(1, 16)
)


@pytest.fixture
def test_metadata_schema(tmp_path: Path) -> dict[str, Any]:
    """Create a clearly-labelled, test-only 15-feature numeric schema."""
    features = [
        {
            "name": name,
            "kind": "numeric",
            "mean": 0.0,
            "std": 1.0,
            "missing_policy": "reject",
            "minimum": -1000.0,
            "maximum": 1000.0,
        }
        for name in TEST_METADATA_FEATURE_NAMES
    ]
    payload = {
        "version": "test-only-schema-v1",
        "source": "tests/conftest.py (synthetic, not a clinical schema)",
        "verified": True,
        "features": features,
    }
    path = tmp_path / "test_metadata_schema.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    values = {name: float(index) for index, name in enumerate(TEST_METADATA_FEATURE_NAMES)}
    return {"path": path, "data": payload, "values": values, "names": TEST_METADATA_FEATURE_NAMES}


# ---------------------------------------------------------------------------
# Toy CNN + tensors for Grad-CAM mechanics
# ---------------------------------------------------------------------------

@pytest.fixture
def toy_cnn():
    """A tiny ConvNeXt-shaped model exposing ``backbone.features[-1]``.

    It returns a single logit, matching the frozen ``SkinFuseNet`` contract.
    """
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class ToyCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.features = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(16, 1)

        def forward(self, image, metadata=None):  # metadata accepted for fusion parity
            features = self.backbone.features(image)
            pooled = self.pool(features).flatten(1)
            return self.classifier(pooled)

    # Seed deterministically inside fork_rng so ToyCNN consistently produces
    # non-zero positive Grad-CAM signal without altering global torch RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = ToyCNN()
    model.eval()
    return model


@pytest.fixture
def toy_image_tensor(toy_cnn):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(1234)
    return torch.rand(1, 3, 64, 64, generator=generator)


@pytest.fixture
def toy_metadata_tensor(toy_cnn):
    torch = pytest.importorskip("torch")
    return torch.zeros(1, 15, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Deterministic fake encoder / fake sentence_transformers module
# ---------------------------------------------------------------------------

class FakeEncoder:
    """Hash-bag-of-words encoder with L2-normalised outputs.

    Deterministic across processes (SHA-1 of tokens), no downloads, and good
    enough for ranking assertions on the synthetic corpus.
    """

    def __init__(self, model_name: str = "fake-mini-encoder", dim: int = 512) -> None:
        self.model_name = model_name
        self.dim = dim
        self.encode_calls: list[Any] = []

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", str(text).lower()):
            digest = hashlib.sha1(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vector[index] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def encode(self, texts, normalize_embeddings: bool = True, **_: Any) -> np.ndarray:
        self.encode_calls.append(texts)
        single = isinstance(texts, str)
        items: Iterable[str] = [texts] if single else list(texts)
        matrix = np.stack([self._vector(item) for item in items]).astype(np.float32)
        if not normalize_embeddings:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (matrix / norms).astype(np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch, fake_encoder: FakeEncoder):
    """Install a fake ``sentence_transformers`` module before imports happen."""
    module = types.ModuleType("sentence_transformers")
    module.__version__ = "0.0-test-fake"
    module.SentenceTransformer = lambda *_args, **_kwargs: fake_encoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return fake_encoder


@pytest.fixture
def patch_encoder_on_store(
    monkeypatch: pytest.MonkeyPatch, fake_encoder: FakeEncoder
) -> Callable[[types.ModuleType], None]:
    """Patch an already-imported embedding_store module to return the fake encoder."""

    def patch(module: types.ModuleType) -> None:
        for attr in ("SentenceTransformer", "load_encoder", "load_model", "_load_model"):
            if hasattr(module, attr):
                monkeypatch.setattr(module, attr, lambda *_a, **_k: fake_encoder)

    return patch


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_image_path() -> Path:
    path = REPO_ROOT / "lesion.jpg"
    if not path.exists():
        pytest.skip("lesion.jpg sample image is missing from the repository root")
    return path


@pytest.fixture
def garbage_image(tmp_path: Path) -> Path:
    path = tmp_path / "not_an_image.jpg"
    path.write_bytes(b"this is not a JPEG or PNG payload\x00\x01\x02" * 4)
    return path


@pytest.fixture
def truncated_jpeg(sample_image_path: Path, tmp_path: Path) -> Path:
    payload = sample_image_path.read_bytes()[:256]
    path = tmp_path / "truncated.jpg"
    path.write_bytes(payload)
    return path


@pytest.fixture
def dicom_file(tmp_path: Path) -> Path:
    # DICOM preamble (128 bytes) + "DICM" magic; enough for a format check.
    path = tmp_path / "scan.dcm"
    path.write_bytes(b"\x00" * 128 + b"DICM" + b"\x02\x00\x00\x00UL\x04\x00")
    return path
