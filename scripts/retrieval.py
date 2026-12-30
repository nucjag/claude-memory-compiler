"""Search the wiki using full text, local embeddings and wikilinks."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import local_bge
import reranker
import utils
from article_context import best_excerpt, render_related_context
from wiki_index import IndexMetadataError, _frontmatter, _text_list

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    (  # noqa: SIM905 - Keep the bilingual stopword list scannable.
        "a an and are as at be by can do does for from how i in is it me of on or "
        "should that the this to was were what when where which who why will with you "
        "а без бы в во где для до его её если же за и из или к как какая какие какой "
        "когда ли мне мы на над не но о об он она они от по под при про с со то у что "
        "чтобы это я"
    ).split()
)
_IDENTIFIER = re.compile(
    r"\b(?:[A-Z]{2,}[A-Za-z0-9]*|[A-Za-z]+[A-Z0-9][A-Za-z0-9]*"
    r"|[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)+)\b"
)
_QUESTION_START = re.compile(
    r"^(?:как|где|когда|почему|зачем|чем|что|сколько|какая|какие|какой|"
    r"how|what|where|when|which|who|why|can|does|should|is|are)\b",
    re.IGNORECASE,
)
_NAME = re.compile(r"[^\W_]+(?:[-_./][^\W_]+)*")
_RRF_OFFSET = 60
_LINK_SEEDS = 3
_LINK_LIMIT = 2
_CONTEXT = re.compile(
    r"(?im)^[ \t]*\*\*Context:\*\*[ \t]*(.*(?:\n(?![ \t]*(?:#{1,6}\s|\*\*[\w ]+:\*\*)).*)*)"
)


def _query_text(query: str) -> str:
    if (
        utils._DAILY_HEADING_RE.search(query)
        or utils._SESSION_HEADING_RE.search(query)
        or utils._NOOP_FLUSH_RE.search(query)
    ):
        return utils._hybrid_query(query)
    return query.strip()


def _is_prose_question(query: str) -> bool:
    text = query.strip()
    return (
        len(text.splitlines()) == 1
        and not text.startswith("#")
        and (text.endswith("?") or _QUESTION_START.match(text) is not None)
    )


def _rerank_query(raw: str, clean: str) -> str:
    contexts = [match[1].strip() for match in _CONTEXT.finditer(raw)]
    if contexts and all(contexts):
        return "\n\n".join(contexts)
    return clean


def _read_articles(root: Path) -> dict[Path, str]:
    if root == utils.KNOWLEDGE_DIR:
        paths = utils.list_all_knowledge_articles()
    elif (resolved := root.resolve()).is_relative_to(root.parent.resolve()):
        paths = [
            path
            for path in sorted(root.rglob("*.md"))
            if path not in {root / "index.md", root / "log.md"}
            and path.is_file()
            and path.resolve().is_relative_to(resolved)
        ]
    else:
        return {}
    texts = {}
    for path in paths:
        try:
            content = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            logger.warning("Skipping unreadable wiki article %s: %s", path, exc)
            continue
        if content.strip():
            texts[path] = content
    return texts


def _target(name: str) -> str:
    return re.split(r"[#|]", name, maxsplit=1)[0].strip().casefold().removesuffix(".md")


def _names(texts: dict[Path, str], root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    targets = {}
    names = defaultdict(set)
    for path, content in texts.items():
        target = path.relative_to(root).with_suffix("").as_posix().casefold()
        targets[target] = path
        names[path.stem.casefold()].add(path)
        try:
            metadata, _ = _frontmatter(content)
            for alias in _text_list(metadata, "aliases"):
                names[" ".join(alias.casefold().split())].add(path)
        except IndexMetadataError:
            # Invalid metadata is reported by the structural linter.
            pass
    unique = {name: next(iter(paths)) for name, paths in names.items() if len(paths) == 1}
    return targets, unique


def _linked(text: str, targets: dict[str, Path], names: dict[str, Path]) -> list[Path]:
    results = []
    for link in utils.extract_wikilinks(text):
        target = _target(link)
        path = targets.get(target) or names.get(" ".join(target.split()))
        if path is not None:
            results.append(path)
    return list(dict.fromkeys(results))


def _exact(query: str, targets: dict[str, Path], names: dict[str, Path]) -> list[Path]:
    linked = _linked(query, targets, names)
    prose = " ".join(utils._WIKILINK_RE.sub(" ", query.casefold()).split())
    matches = []
    for match in _NAME.finditer(prose):
        name = match[0].removesuffix(".md")
        path = targets.get(name) or names.get(name)
        if path is not None:
            matches.append((match.start(), path))
    for name, path in names.items():
        if _NAME.fullmatch(name):
            continue
        match = re.search(rf"(?<![\w/-]){re.escape(name)}(?![\w/-])", prose)
        if match:
            matches.append((match.start(), path))
    return list(dict.fromkeys([*linked, *(path for _, path in sorted(matches))]))


def _bm25(texts: dict[Path, str], query: str, *, require_support: bool = True) -> list[Path]:
    terms = set(_WORD.findall(query.casefold())) - _STOP_WORDS
    if not terms:
        return []
    frequencies = {
        path: Counter(_WORD.findall(f"{path.stem}\n{content}".casefold()))
        for path, content in texts.items()
    }
    sizes = {path: sum(counts.values()) for path, counts in frequencies.items()}
    average = sum(sizes.values()) / len(sizes)
    if not average:
        return []
    document_frequency = Counter(term for counts in frequencies.values() for term in counts)
    if (
        require_support
        and len(terms) >= 3
        and not any(len(terms.intersection(counts)) >= 2 for counts in frequencies.values())
    ):
        # A lone match in a prose question is too weak to seed link expansion.
        # Keep known technical identifiers and short commands searchable verbatim.
        identifiers = set(_WORD.findall(" ".join(_IDENTIFIER.findall(query)).casefold()))
        short_ascii = {term for term in terms if term.isascii() and len(term) <= 3}
        if not any(document_frequency[term] for term in terms & (identifiers | short_ascii)):
            return []
    weights = {
        term: math.log1p(
            (len(texts) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5)
        )
        for term in terms
    }
    scores = {}
    for path, counts in frequencies.items():
        length_penalty = 1.2 * (0.25 + 0.75 * sizes[path] / average)
        score = math.fsum(
            weights[term] * counts[term] * 2.2 / (counts[term] + length_penalty)
            for term in terms.intersection(counts)
        )
        if score > 0:
            scores[path] = score
    return sorted(scores, key=lambda path: (-scores[path], path))


def _semantic(texts: dict[Path, str], query: str) -> dict[Path, str]:
    mode = os.environ.get("CLAUDE_WIKI_SEMANTIC")
    if mode == "0":
        return {}
    try:
        if not local_bge.available():
            if mode == "strict":
                raise RuntimeError("Local BGE-M3 model is unavailable")
            logger.warning("Local BGE-M3 model is unavailable, using BM25")
            return {}
        from semantic import rank_sections

        return dict(rank_sections(texts, query))
    except Exception as exc:
        if mode == "strict":
            raise
        logger.warning("Local semantic ranking failed, using BM25: %s", exc)
        return {}


def _fuse(*rankings: tuple[list[Path], float]) -> list[Path]:
    scores: dict[Path, float] = defaultdict(float)
    for ranked, weight in rankings:
        for rank, path in enumerate(ranked, start=1):
            scores[path] += weight / (_RRF_OFFSET + rank)
    # Stable sorting preserves the first ranking on ties.
    return sorted(scores, key=scores.__getitem__, reverse=True)


def _retrieve(raw: str, n: int, root: Path) -> tuple[list[Path], dict[Path, str]]:
    query = _query_text(raw)
    if n <= 0 or not query:
        return [], {}
    texts = _read_articles(root)
    if not texts:
        return [], {}
    targets, names = _names(texts, root)
    exact = _exact(query, targets, names)
    if len(exact) >= n:
        return exact[:n], {}

    semantic = _semantic(texts, query)
    lexical = _bm25(texts, query, require_support=_is_prose_question(raw))
    ranked = _fuse((lexical, 1), (list(semantic), 1))
    ranked = [path for path in ranked if path not in exact]
    direct = [*exact, *ranked]
    slots = n - len(exact)
    reservable = min(_LINK_LIMIT, slots // 4)
    strong_count = max(1, slots - reservable)
    seen = {*exact, *ranked[:strong_count]}
    neighbors = []
    for seed in direct[:_LINK_SEEDS]:
        for path in _linked(texts[seed], targets, names):
            if path in seen:
                continue
            seen.add(path)
            neighbors.append(path)
            if len(neighbors) == _LINK_LIMIT:
                break
        if len(neighbors) == _LINK_LIMIT:
            break

    # Give related articles a limited share while keeping the strongest direct matches.
    ranked = [path for path in ranked if path not in neighbors]
    direct_slots = max(1, slots - min(reservable, len(neighbors)))
    candidates = [*ranked[:direct_slots], *neighbors, *ranked[direct_slots:]]
    shortlist = candidates[: reranker.CANDIDATE_LIMIT]
    rank_query = _rerank_query(raw, query)
    if reranker.enabled(rank_query, len(shortlist)):
        passages = [
            (path, semantic.get(path) or best_excerpt(texts[path], rank_query))
            for path in shortlist
        ]
        refined = reranker.rerank(rank_query, passages)
        # A small preference for the cross-encoder lets it resolve conflicting ranks.
        candidates = _fuse((shortlist, 1), (refined, 1.2)) + candidates[len(shortlist) :]
    return [*exact, *candidates[:slots]], semantic


def search(query: str, n: int = 8) -> list[Path]:
    """Return up to n distinct wiki articles in relevance order."""
    return _retrieve(query, n, utils.KNOWLEDGE_DIR)[0]


def render(paths: list[Path], root: Path, query: str, max_chars: int = 60_000) -> str:
    """Render matching article excerpts within the requested budget."""
    return render_related_context(paths, root, _query_text(query), max_chars)


def select(
    query: str, n: int = 8, *, root: Path | None = None, max_chars: int = 60_000
) -> tuple[list[Path], str]:
    """Retrieve and render in one pass so the winning semantic passages remain available."""
    root = utils.KNOWLEDGE_DIR if root is None else root
    paths, fragments = _retrieve(query, n, root)
    context = render_related_context(
        paths, root, _query_text(query), max_chars, fragments=fragments
    )
    return paths, context
