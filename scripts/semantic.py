"""Local semantic retrieval and duplicate suggestions for wiki articles."""

from __future__ import annotations

import hashlib
import json
import math
import re
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

import config
from local_bge import DIMENSIONS
from wiki_index import H1, _display_name, _frontmatter, _text, _text_list

_PREPARATION_VERSION = 1
_QUERY_BYTES = 240
_QUERY_OVERLAP = 36
_MIN_QUERY_COSINE = 0.47

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_REFERENCE_SECTION = re.compile(
    r"^(?:sources?(?: consulted)?|references?|related(?: concepts?| articles?)?|"
    r"backlinks?|источники|ссылки|связанные (?:статьи|концепции))$",
    re.IGNORECASE,
)
_FENCED_BLOCK = re.compile(r"(?ms)^ {0,3}(\x60{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$")
_MARKDOWN_LINK = re.compile(r"!?\[([^\]\n]+)\]\([^)\n]+\)")
_WIKILINK = re.compile(r"!?\[\[([^|\]\n]+)(?:\|([^\]\n]+))?\]\]")
_REFERENCE_PATH = re.compile(
    r"(?<![\w/])(?:(?:\.{1,2}/|~/|/|(?:concepts|connections|daily|knowledge|qa)/)"
    r"[\w./@+-]+|(?:[.\w-]+/)+[\w@+-]+(?:\.[\w@+-]+)+)"
)
_URL = re.compile(r"https?://[^\s<>]+")


class _Encoder(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]: ...


def _load_encoder() -> _Encoder:
    from local_bge import load_encoder

    return load_encoder()


def _plain(text: str) -> str:
    text = _WIKILINK.sub(r"\2", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _REFERENCE_PATH.sub("", _URL.sub("", text))
    return " ".join(text.split())


def _intro(body: str) -> str:
    body = _FENCED_BLOCK.sub("", re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL))
    lines = []
    references_level = 0
    for line in body.splitlines():
        heading = _HEADING.fullmatch(line)
        if heading:
            level = len(heading[1])
            if references_level and level > references_level:
                continue
            references_level = level if _REFERENCE_SECTION.fullmatch(heading[2]) else 0
        elif not references_level and not line.startswith("|"):
            lines.append(line)
    return _plain(" ".join(lines))[:550]


def _article_text(path: Path, content: str) -> str:
    metadata, body = _frontmatter(content.removeprefix("\ufeff"))
    heading = H1.search(body)
    title = _text(metadata, "title") or (heading[1] if heading else _display_name(path.stem))
    summary = _text(metadata, "summary")
    aliases = ", ".join(_text_list(metadata, "aliases"))
    parts = (_plain(title), _plain(summary)[:250], _plain(aliases)[:120], _intro(body))
    return "\n".join(dict.fromkeys(part for part in parts if part))


def _query_chunks(log_text: str) -> list[str]:
    # Keep windows below the BGE-M3 token limit even for dense code or multilingual text.
    # The byte budget leaves room for the query prefix and special tokens.
    data = re.sub(r"\s+", " ", log_text.strip()).encode("utf-8")
    chunks = []
    start = 0
    while start < len(data):
        end = min(start + _QUERY_BYTES, len(data))
        if end < len(data):
            boundary = data.rfind(b" ", end - _QUERY_OVERLAP, end)
            if boundary != -1:
                end = boundary
        chunks.append(data[start:end].decode("utf-8", errors="ignore").strip())
        if end == len(data):
            break
        overlap_start = end - _QUERY_OVERLAP
        boundary = data.find(b" ", overlap_start, end - _QUERY_OVERLAP // 2)
        start = boundary + 1 if boundary != -1 else overlap_start
    return chunks


def _read_cache(path: Path, fingerprint: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if (
        isinstance(payload, dict)
        and payload.get("preparation") == _PREPARATION_VERSION
        and payload.get("model") == fingerprint
        and isinstance(payload.get("articles"), dict)
    ):
        return payload["articles"]
    return {}


def _write_cache(path: Path, fingerprint: str, articles: dict) -> None:
    payload = {
        "preparation": _PREPARATION_VERSION,
        "model": fingerprint,
        "articles": articles,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _valid_vector(vector: object) -> bool:
    return (
        isinstance(vector, list)
        and len(vector) == DIMENSIONS
        and all(type(value) in (int, float) and -1 <= value <= 1 for value in vector)
        and math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-4)
    )


def _encode(encoder: _Encoder, texts: list[str], *, query: bool = False) -> list[list[float]]:
    vectors = encoder.encode(texts, query=query)
    if len(vectors) != len(texts) or not all(_valid_vector(vector) for vector in vectors):
        raise ValueError("Local BGE-M3 returned invalid vectors")
    return vectors


def _cache_path() -> Path:
    return config.ROOT_DIR / ".runtime" / "semantic-vectors.json"


def _article_vectors(encoder: _Encoder, texts: dict[Path, str]) -> dict[Path, list[float]]:
    path = _cache_path()
    cached = _read_cache(path, encoder.fingerprint)
    current = {}
    vectors = {}
    missing = {}
    for article, text in sorted(texts.items()):
        relative = article.relative_to(config.ROOT_DIR).as_posix()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        entry = cached.get(relative)
        if (
            isinstance(entry, dict)
            and entry.get("hash") == digest
            and _valid_vector(entry.get("vector"))
        ):
            vectors[article] = entry["vector"]
            current[relative] = entry
        else:
            missing[article] = (relative, digest, _article_text(article, text))
    if missing:
        encoded = _encode(encoder, [prepared for _, _, prepared in missing.values()])
        for (article, (relative, digest, _)), vector in zip(missing.items(), encoded, strict=True):
            vectors[article] = vector
            current[relative] = {"hash": digest, "vector": vector}
    if current != cached:
        _write_cache(path, encoder.fingerprint, current)
    return vectors


def _similarity(left: list[float], right: list[float]) -> float:
    # BGE-M3 returns normalized vectors, so their dot product is cosine similarity.
    return min(1.0, max(-1.0, sum(a * b for a, b in zip(left, right, strict=True))))


def rank(texts: dict[Path, str], log_text: str) -> list[Path]:
    """Rank articles with a sufficiently similar daily-log chunk."""
    if not texts:
        _cache_path().unlink(missing_ok=True)
        return []
    chunks = _query_chunks(log_text)
    if not chunks:
        return []
    encoder = _load_encoder()
    articles = _article_vectors(encoder, texts)
    queries = _encode(encoder, chunks, query=True)

    scores = {
        path: max(_similarity(vector, query) for query in queries)
        for path, vector in articles.items()
    }
    return sorted(
        (path for path, score in scores.items() if score >= _MIN_QUERY_COSINE),
        key=lambda path: (-scores[path], path),
    )


def duplicate_pairs(
    texts: dict[Path, str], threshold: float = 0.82
) -> list[tuple[float, Path, Path]]:
    """Return unique pairs meeting the cosine threshold, strongest first."""
    if not texts:
        _cache_path().unlink(missing_ok=True)
        return []
    vectors = _article_vectors(_load_encoder(), texts)
    pairs = []
    for left, right in combinations(sorted(vectors), 2):
        score = _similarity(vectors[left], vectors[right])
        if score >= threshold:
            pairs.append((score, left, right))
    return sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2]))
