"""Local semantic retrieval and duplicate suggestions for wiki articles."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

import config
from local_bge import DIMENSIONS
from wiki_index import H1, _display_name, _frontmatter, _text, _text_list

_PREPARATION_VERSION = 1
_SECTIONS_VERSION = 1
_SECTION_BATCH_SIZE = 32
_QUERY_BYTES = 240
_QUERY_OVERLAP = 36
_MIN_QUERY_COSINE = 0.47
_SECTION_RRF_OFFSET = 10

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_REFERENCE_SECTION = re.compile(
    r"^(?:sources?(?: consulted)?|references?|related(?: concepts?| articles?)?|"
    r"backlinks?|источники|ссылки|связанные (?:статьи|концепции))$",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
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

    def passage_chunks(self, prefix: str, text: str) -> list[str]: ...

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]: ...


def _load_encoder() -> _Encoder:
    from local_bge import load_encoder

    return load_encoder()


def _plain(text: str) -> str:
    text = _WIKILINK.sub(r"\2", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _REFERENCE_PATH.sub("", _URL.sub("", text))
    return " ".join(text.split())


def _intro(body: str, *, strip_reference_colon: bool = False) -> str:
    body = _FENCED_BLOCK.sub("", re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL))
    lines = []
    references_level = 0
    for line in body.splitlines():
        heading = _HEADING.fullmatch(line)
        if heading:
            level = len(heading[1])
            if references_level and level > references_level:
                continue
            label = heading[2].rstrip(":").rstrip() if strip_reference_colon else heading[2]
            references_level = level if _REFERENCE_SECTION.fullmatch(label) else 0
        elif not references_level and not line.startswith("|"):
            lines.append(line)
    return _plain(" ".join(lines))[:550]


def _article_text(path: Path, content: str, *, strip_reference_colon: bool = False) -> str:
    metadata, body = _frontmatter(content.removeprefix("\ufeff"))
    heading = H1.search(body)
    title = _text(metadata, "title") or (heading[1] if heading else _display_name(path.stem))
    summary = _text(metadata, "summary")
    aliases = ", ".join(_text_list(metadata, "aliases"))
    intro = _intro(body, strip_reference_colon=strip_reference_colon)
    parts = (_plain(title), _plain(summary)[:250], _plain(aliases)[:120], intro)
    return "\n".join(dict.fromkeys(part for part in parts if part))


def _sections(body: str) -> list[tuple[str, str]]:
    sections = []
    heading = ""
    lines = []
    references_level = 0
    fence = ""
    for line in re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).splitlines():
        marker = _FENCE.fullmatch(line)
        if marker:
            if not fence:
                fence = marker[1]
                # An opening backtick fence cannot contain backticks in its info string.
                if fence[0] == "`" and "`" in marker[2]:
                    fence = ""
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        if fence or marker:
            if not references_level:
                lines.append(line)
            continue
        match = _HEADING.fullmatch(line)
        if not match:
            if not references_level:
                lines.append(line)
            continue
        level = len(match[1])
        if references_level and level > references_level:
            continue
        if lines and (section := "\n".join(lines).strip("\n")).strip():
            sections.append((heading, section))
        references_level = (
            level if _REFERENCE_SECTION.fullmatch(match[2].rstrip(":").rstrip()) else 0
        )
        heading = "" if level == 1 else line.strip()
        lines = []
    if lines and (section := "\n".join(lines).strip("\n")).strip():
        sections.append((heading, section))
    return sections


def _section_texts(encoder: _Encoder, path: Path, content: str) -> list[tuple[str, str]]:
    metadata, body = _frontmatter(content.removeprefix("\ufeff"))
    heading = H1.search(_FENCED_BLOCK.sub("", body))
    title = _text(metadata, "title") or (heading[1] if heading else _display_name(path.stem))
    summary = _text(metadata, "summary")
    aliases = ", ".join(_text_list(metadata, "aliases"))

    def clip(value: str, budget: int) -> str:
        return _plain(value).encode("utf-8")[:budget].decode("utf-8", errors="ignore")

    context = (clip(title, 72), clip(summary, 48), clip(aliases, 24))
    sections = _sections(body)
    if not sections:
        return [("\n".join(filter(None, context)), title)]
    passages = []
    for section_heading, section in sections:
        prefix = "\n".join(dict.fromkeys(filter(None, (*context, clip(section_heading, 40)))))
        prefix += "\n" if prefix else ""
        for chunk in encoder.passage_chunks(prefix, section):
            snippet = "\n".join(filter(None, (section_heading, chunk.strip("\n"))))
            passages.append((prefix + chunk, snippet))
    return passages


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


def _read_cache(path: Path, fingerprint: str, preparation: int = _PREPARATION_VERSION) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if (
        isinstance(payload, dict)
        and payload.get("preparation") == preparation
        and payload.get("model") == fingerprint
        and isinstance(payload.get("articles"), dict)
    ):
        return payload["articles"]
    return {}


def _write_cache(
    path: Path, fingerprint: str, articles: dict, preparation: int = _PREPARATION_VERSION
) -> None:
    payload = {
        "preparation": preparation,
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


def _sections_cache_path() -> Path:
    directory = Path(
        os.environ.get(
            "CLAUDE_WIKI_SECTION_CACHE_DIR",
            Path.home() / ".cache" / "claude-memory-compiler" / "sections",
        )
    )
    wiki = hashlib.sha256(str(config.ROOT_DIR.resolve()).encode("utf-8")).hexdigest()
    return directory / f"{wiki}.json"


def _section_vectors(
    encoder: _Encoder, texts: dict[Path, str]
) -> tuple[dict[Path, list[tuple[str, list[float]]]], dict[Path, list[float]]]:
    path = _sections_cache_path()
    cached = _read_cache(path, encoder.fingerprint, _SECTIONS_VERSION)
    current = {}
    articles = {}
    article_keys = {}
    missing = {}
    legacy = None

    def register(passage: str) -> str:
        key = hashlib.sha256(passage.encode("utf-8")).hexdigest()
        if key not in current and key not in missing:
            vector = cached.get(key)
            if _valid_vector(vector):
                current[key] = vector
            else:
                missing[key] = passage
        return key

    for article, text in sorted(texts.items()):
        prepared = _article_text(article, text, strip_reference_colon=True)
        article_key = register(prepared)
        article_keys[article] = article_key
        if article_key in missing and article.is_relative_to(config.ROOT_DIR):
            if legacy is None:
                legacy = _read_cache(_cache_path(), encoder.fingerprint)
            relative = article.relative_to(config.ROOT_DIR).as_posix()
            entry = legacy.get(relative)
            if (
                isinstance(entry, dict)
                and entry.get("hash") == hashlib.sha256(text.encode("utf-8")).hexdigest()
                and _valid_vector(entry.get("vector"))
                and prepared == _article_text(article, text)
            ):
                current[article_key] = entry["vector"]
                del missing[article_key]
        articles[article] = [
            (snippet, register(passage))
            for passage, snippet in _section_texts(encoder, article, text)
        ]

    pending = list(missing.items())
    for start in range(0, len(pending), _SECTION_BATCH_SIZE):
        batch = pending[start : start + _SECTION_BATCH_SIZE]
        encoded = _encode(encoder, [passage for _, passage in batch])
        for (key, _), vector in zip(batch, encoded, strict=True):
            current[key] = vector
    if current != cached:
        _write_cache(path, encoder.fingerprint, current, _SECTIONS_VERSION)
    sections = {
        article: [(snippet, current[key]) for snippet, key in passages]
        for article, passages in articles.items()
    }
    return sections, {article: current[key] for article, key in article_keys.items()}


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


def _passage_scores(passages: list[list[float]], queries: list[list[float]]) -> list[float]:
    try:
        import numpy as np
    except ImportError:
        return [max(_similarity(passage, query) for query in queries) for passage in passages]
    scores = np.asarray(passages) @ np.asarray(queries).T
    return np.clip(scores.max(axis=1), -1.0, 1.0).tolist()


def warm_sections(texts: dict[Path, str]) -> int:
    """Populate the local passage cache and return the number of passages."""
    encoder = _load_encoder()
    if not texts:
        _sections_cache_path().unlink(missing_ok=True)
        return 0
    sections, _ = _section_vectors(encoder, texts)
    return sum(map(len, sections.values()))


def rank_sections(texts: dict[Path, str], query: str) -> list[tuple[Path, str]]:
    """Return each sufficiently similar article with its strongest original passage."""
    if not texts:
        _sections_cache_path().unlink(missing_ok=True)
        return []
    if not query.strip():
        return []
    encoder = _load_encoder()
    chunks = encoder.passage_chunks("", query.strip())
    articles, general = _section_vectors(encoder, texts)
    queries = _encode(encoder, chunks, query=True)
    passages = [
        (article, snippet, embedding)
        for article, sections in articles.items()
        for snippet, embedding in sections
    ]
    scores = _passage_scores([embedding for _, _, embedding in passages], queries)
    matches = {}
    for (article, snippet, _), score in zip(passages, scores, strict=True):
        if score > matches.get(article, (-math.inf, ""))[0]:
            matches[article] = (score, snippet)
    general_scores = dict(
        zip(general, _passage_scores(list(general.values()), queries), strict=True)
    )
    # Fuse only relevant matches so each ranking can contribute independently.
    fused = {}
    for ranking in ({article: score for article, (score, _) in matches.items()}, general_scores):
        eligible = sorted(
            (article for article, score in ranking.items() if score >= _MIN_QUERY_COSINE),
            key=lambda article: (-ranking[article], article),
        )
        for position, article in enumerate(eligible, start=1):
            fused[article] = fused.get(article, 0.0) + 1 / (_SECTION_RRF_OFFSET + position)
    ranked = sorted(fused, key=lambda article: (-fused[article], article))
    return [(article, matches[article][1]) for article in ranked]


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
