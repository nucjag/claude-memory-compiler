"""Optional offline CPU cross-encoder for the wiki retrieval shortlist."""

from __future__ import annotations

import hashlib
import logging
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

_MODEL_DIR = Path.home() / ".cache" / "claude-memory-compiler" / "bge-reranker-v2-m3"
# onnx-community/bge-reranker-v2-m3-ONNX at 6f5ff65298512715a1e669753bc754d2bc8f367b.
_MODEL_FILE = "model_quantized.onnx"
_TOKENIZER_FILE = "tokenizer.json"
_SHA256 = {
    _MODEL_FILE: "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
    _TOKENIZER_FILE: "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
}
_MAX_TOKENS = 256
_MAX_QUERY_TOKENS = 128
_MAX_QUERY_CHARS = 1000
_MAX_PASSAGE_CHARS = 2000
CANDIDATE_LIMIT = 12


@dataclass
class RerankStats:
    attempted: int = 0
    applied: int = 0
    budget_skipped: int = 0
    strict: bool = False


_STATS: ContextVar[RerankStats | None] = ContextVar("rerank_stats", default=None)


@contextmanager
def measure(*, strict: bool = False):
    """Measure reranker coverage for the current benchmark."""
    stats = RerankStats(strict=strict)
    token = _STATS.set(stats)
    try:
        yield stats
    finally:
        _STATS.reset(token)


def available() -> bool:
    return (
        os.environ.get("CLAUDE_WIKI_RERANK") != "0"
        and os.environ.get("CLAUDE_WIKI_SEMANTIC") != "0"
        and all((_MODEL_DIR / name).is_file() for name in _SHA256)
    )


def enabled(query: str, count: int) -> bool:
    if count < 2 or not query:
        return False
    stats = _STATS.get()
    if not available():
        if stats is not None and stats.strict:
            raise RuntimeError("Local BGE reranker unavailable or disabled")
        return False
    if len(query) <= _MAX_QUERY_CHARS:
        return True
    if stats is not None:
        stats.budget_skipped += 1
    return False


def require_model() -> None:
    """Validate the configured local model when the benchmark explicitly requires it."""
    if not available():
        raise RuntimeError("Local BGE reranker unavailable or disabled")
    try:
        _model()
    except Exception as exc:
        raise RuntimeError(f"Cannot load the local BGE reranker: {exc}") from exc


def _file_signature(path: Path) -> tuple[Path, int, int, int]:
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _load(
    model: tuple[Path, int, int, int], tokenizer_file: tuple[Path, int, int, int]
) -> tuple[Tokenizer, InferenceSession]:
    for path, *_ in (model, tokenizer_file):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != _SHA256[path.name]:
            raise RuntimeError(f"SHA-256 mismatch for local BGE reranker file {path}")

    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file[0]))
    tokenizer.enable_truncation(max_length=_MAX_TOKENS, strategy="only_second")
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    ort.disable_telemetry_events()
    session = ort.InferenceSession(
        str(model[0]), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def _model() -> tuple[Tokenizer, InferenceSession]:
    return _load(
        _file_signature(_MODEL_DIR / _MODEL_FILE),
        _file_signature(_MODEL_DIR / _TOKENIZER_FILE),
    )


def _scores(query: str, passages: list[str]) -> list[float]:
    import numpy as np

    tokenizer, session = _model()
    if len(tokenizer.encode(query, add_special_tokens=False).ids) > _MAX_QUERY_TOKENS:
        return []
    required = {"input_ids", "attention_mask"}
    inputs = {output.name for output in session.get_inputs()}
    if not required <= inputs <= required | {"token_type_ids"}:
        raise RuntimeError(f"Unexpected BGE reranker inputs: {sorted(inputs)}")
    scores = []
    for passage in passages:
        tokens = tokenizer.encode(query, passage[:_MAX_PASSAGE_CHARS])
        features = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        (logits,) = session.run(["logits"], {name: features[name] for name in inputs})
        if logits.shape != (1, 1) or not math.isfinite(score := float(logits[0, 0])):
            raise RuntimeError("Local BGE reranker produced an invalid score")
        scores.append(score)
    return scores


def rerank(query: str, candidates: list[tuple[Path, str]]) -> list[Path]:
    """Rank eligible candidates, preserving input order on ties and unavailability."""
    paths = [path for path, _ in candidates]
    query = query.strip()
    if not enabled(query, len(paths)):
        return paths
    shortlist = candidates[:CANDIDATE_LIMIT]
    stats = _STATS.get()
    if stats is not None:
        stats.attempted += 1
    try:
        scores = _scores(query, [passage for _, passage in shortlist])
        if scores:
            if stats is not None:
                stats.applied += 1
            order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            return [paths[i] for i in order] + paths[len(shortlist) :]
        if stats is not None:
            stats.attempted -= 1
            stats.budget_skipped += 1
    except Exception as exc:
        if stats is not None and stats.strict:
            raise RuntimeError(f"Local BGE reranking failed: {exc}") from exc
        logger.warning("Local BGE reranking failed, using the initial ranking: %s", exc)
    return paths
