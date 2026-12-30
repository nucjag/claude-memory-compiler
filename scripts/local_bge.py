"""Offline CPU embeddings using the pinned BGE-M3 ONNX model."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

_MODEL_DIR = Path.home() / ".cache" / "claude-memory-compiler" / "bge-m3"
_MODEL_REVISION = "4de13258303883538bd53b696b452bf8099f0858"  # Xenova/bge-m3
_MODEL_FILE = "model_quantized.onnx"
_TOKENIZER_FILE = "tokenizer.json"
_SHA256 = {
    _MODEL_FILE: "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d",
    _TOKENIZER_FILE: "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
}

DIMENSIONS = 1024
_MAX_TOKENS = 256
_OUTPUT_NAME = "last_hidden_state"


def available() -> bool:
    """Check whether the model files are present without reading them."""
    return all((_MODEL_DIR / filename).is_file() for filename in _SHA256)


def load_encoder() -> LocalBGEEncoder:
    """Verify and load the local model. Raise RuntimeError when unavailable."""
    model = _file_signature(_MODEL_DIR / _MODEL_FILE)
    tokenizer = _file_signature(_MODEL_DIR / _TOKENIZER_FILE)
    return _load_encoder(model, tokenizer)


def _file_signature(path: Path) -> tuple[Path, int, int, int]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise RuntimeError(f"Cannot read local BGE-M3 file {path}: {exc}") from exc
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _load_encoder(
    model: tuple[Path, int, int, int], tokenizer_file: tuple[Path, int, int, int]
) -> LocalBGEEncoder:
    for path, *_ in (model, tokenizer_file):
        try:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise RuntimeError(f"Cannot read local BGE-M3 file {path}: {exc}") from exc
        if actual != _SHA256[path.name]:
            raise RuntimeError(f"SHA-256 mismatch for local BGE-M3 file {path}")

    try:
        import numpy  # noqa: F401
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local BGE-M3 requires the semantic extra (uv sync --extra semantic)"
        ) from exc

    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_file[0]))
        tokenizer.enable_truncation(max_length=_MAX_TOKENS, direction="right")
        tokenizer.no_padding()
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(model[0]),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise RuntimeError(f"Cannot load the local BGE-M3 encoder: {exc}") from exc
    return LocalBGEEncoder(tokenizer, session)


class LocalBGEEncoder:
    def __init__(self, tokenizer: Tokenizer, session: InferenceSession):
        self._tokenizer = tokenizer
        self._session = session
        self._inputs = {item.name for item in session.get_inputs()}
        required_inputs = {"input_ids", "attention_mask"}
        if not required_inputs <= self._inputs <= required_inputs | {"token_type_ids"}:
            raise RuntimeError(f"Unexpected local BGE-M3 model inputs: {sorted(self._inputs)}")
        if _OUTPUT_NAME not in {item.name for item in session.get_outputs()}:
            raise RuntimeError(f"Missing local BGE-M3 model output {_OUTPUT_NAME}")

        # Bump the preprocessing version when changing tokenization, pooling or normalization.
        processing = (
            f"v1:right-truncate:no-padding:cls:l2:no-prefix:single:{DIMENSIONS}:{_MAX_TOKENS}"
        )
        source = ":".join((_MODEL_REVISION, _SHA256[_MODEL_FILE], _SHA256[_TOKENIZER_FILE]))
        self.fingerprint = hashlib.sha256(f"{source}:{processing}".encode()).hexdigest()

    def passage_chunks(self, prefix: str, text: str) -> list[str]:
        """Split source text at tokenizer offsets, keeping space for context and special tokens."""
        passage_tokens = _MAX_TOKENS - 2
        overlap_tokens = 32
        chunks = []
        while text:
            offsets = self._tokenizer.encode(prefix + text, add_special_tokens=False).offsets
            if len(offsets) <= passage_tokens:
                chunks.append(text)
                break
            end = offsets[passage_tokens - 1][1] - len(prefix)
            next_start = offsets[passage_tokens - overlap_tokens][0] - len(prefix)
            if end <= 0 or next_start <= 0:
                raise RuntimeError("Local BGE-M3 passage context exceeds the token limit")
            chunks.append(text[:end])
            text = text[next_start:]
        return chunks

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        """Encode questions or passages as unit-length vectors with identical preprocessing."""
        import numpy as np

        vectors: list[list[float]] = []
        # Dynamic ONNX quantization makes embeddings depend on the other texts in a batch.
        for text in texts:
            try:
                tokens = self._tokenizer.encode(text)
                inputs = {
                    "input_ids": np.asarray([tokens.ids], dtype=np.int64),
                    "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
                }
                if "token_type_ids" in self._inputs:
                    inputs["token_type_ids"] = np.asarray([tokens.type_ids], dtype=np.int64)
                (hidden,) = self._session.run([_OUTPUT_NAME], inputs)
            except Exception as exc:
                raise RuntimeError(f"Local BGE-M3 inference failed: {exc}") from exc

            if not tokens.ids or hidden.shape != (1, len(tokens.ids), DIMENSIONS):
                raise RuntimeError(f"Unexpected local BGE-M3 output shape: {hidden.shape}")
            cls = hidden[0, 0].astype(np.float64)
            norm = np.linalg.norm(cls)
            if not np.isfinite(norm) or norm == 0:
                raise RuntimeError("Local BGE-M3 produced an invalid embedding")
            vectors.append((cls / norm).tolist())
        return vectors
