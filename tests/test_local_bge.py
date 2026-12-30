"""Test the offline encoder without a trained model or network access."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local_bge


def test_model_files_are_verified_before_importing_optional_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(local_bge, "_MODEL_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    for name in local_bge._SHA256:
        assert not local_bge.available()
        (tmp_path / name).write_bytes(b"fixture")

    assert local_bge.available()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        local_bge.load_encoder()

    valid_digest = hashlib.sha256(b"fixture").hexdigest()
    for name in local_bge._SHA256:
        monkeypatch.setitem(local_bge._SHA256, name, valid_digest)
    with pytest.raises(RuntimeError, match="semantic extra"):
        local_bge.load_encoder()


class FakeTokenizer:
    def __init__(self):
        self.texts = []

    def encode(self, text):
        self.texts.append(text)
        return SimpleNamespace(attention_mask=[1, 1, 1], ids=[2, 3, 4], type_ids=[0, 0, 0])


class FakeSession:
    def __init__(self, np, defect=None):
        self._np = np
        self._defect = defect

    def get_inputs(self):
        return [
            SimpleNamespace(name=name) for name in ("input_ids", "attention_mask", "token_type_ids")
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="last_hidden_state")]

    def run(self, outputs, inputs):
        assert outputs == ["last_hidden_state"]
        assert inputs["input_ids"].dtype == self._np.int64
        mask = inputs["attention_mask"]
        assert inputs["token_type_ids"].tolist() == [[0, 0, 0]]
        assert mask.tolist() == [[1, 1, 1]]
        hidden = self._np.zeros((*mask.shape, local_bge.DIMENSIONS), dtype=self._np.float32)
        hidden[0, 0, :2] = [3, 4]
        hidden[0, 1, 2] = 999
        hidden[0, 2, 3] = 999
        if self._defect == "nan":
            hidden[:, 0, 0] = self._np.nan
        elif self._defect == "zero":
            hidden[0, 0, :] = 0
        elif self._defect == "shape":
            hidden = hidden[:, :, :-1]
        return [hidden]


@pytest.fixture
def np():
    import numpy

    return numpy


def test_encode_uses_only_cls_and_applies_no_prefixes(np):
    tokenizer = FakeTokenizer()
    encoder = local_bge.LocalBGEEncoder(tokenizer, FakeSession(np))

    vectors = encoder.encode(["кот", "собака", "птица"])
    assert encoder.encode(["кот"], query=True) == vectors[:1]
    assert encoder.encode([]) == []
    assert tokenizer.texts == ["кот", "собака", "птица", "кот"]
    assert len(vectors) == 3
    for vector in vectors:
        assert len(vector) == 1024
        assert vector[:3] == pytest.approx([0.6, 0.8, 0.0])
        assert np.linalg.norm(vector) == pytest.approx(1.0)


@pytest.mark.parametrize("defect", ["nan", "zero", "shape"])
def test_invalid_vectors_are_rejected(np, defect):
    encoder = local_bge.LocalBGEEncoder(FakeTokenizer(), FakeSession(np, defect))

    with pytest.raises(RuntimeError, match="invalid embedding|output shape"):
        encoder.encode(["кошка"])


def test_fingerprint_changes_with_model_and_processing(np, monkeypatch):
    tokenizer = FakeTokenizer()
    session = FakeSession(np)
    before = local_bge.LocalBGEEncoder(tokenizer, session).fingerprint
    assert local_bge.LocalBGEEncoder(tokenizer, session).fingerprint == before

    monkeypatch.setattr(local_bge, "_MAX_TOKENS", 128)
    after = local_bge.LocalBGEEncoder(tokenizer, session).fingerprint
    assert after != before

    monkeypatch.setitem(local_bge._SHA256, local_bge._MODEL_FILE, "different digest")
    assert local_bge.LocalBGEEncoder(tokenizer, session).fingerprint != after


def test_model_cache_reuses_session_and_checks_changed_files(tmp_path, np, monkeypatch):
    monkeypatch.setattr(local_bge, "_MODEL_DIR", tmp_path)
    valid_digest = hashlib.sha256(b"fixture").hexdigest()
    for name in local_bge._SHA256:
        (tmp_path / name).write_bytes(b"fixture")
        monkeypatch.setitem(local_bge._SHA256, name, valid_digest)

    def make_session(path, *, sess_options, providers):
        assert path == str(tmp_path / local_bge._MODEL_FILE)
        assert providers == ["CPUExecutionProvider"]
        assert sess_options.intra_op_num_threads == 2
        return FakeSession(np)

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=SimpleNamespace,
            disable_telemetry_events=lambda: None,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
            InferenceSession=make_session,
        ),
    )
    tokenizer = FakeTokenizer()
    tokenizer_settings = []
    tokenizer.enable_truncation = lambda **kwargs: tokenizer_settings.append(kwargs)
    tokenizer.no_padding = lambda: tokenizer_settings.append("no padding")
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: tokenizer)),
    )

    encoder = local_bge.load_encoder()
    assert local_bge.load_encoder() is encoder
    assert tokenizer_settings == [{"max_length": 256, "direction": "right"}, "no padding"]

    (tmp_path / local_bge._MODEL_FILE).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        local_bge.load_encoder()
