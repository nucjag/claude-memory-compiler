"""Render a strictly bounded read-only context from ranked wiki articles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from wiki_index import H1, IndexMetadataError, _frontmatter

_SEPARATOR = "\n\n"
_GAP = "\n\n[…]\n\n"
_EXCERPT = "(Excerpt. Open the article for the full text.)\n"
_MIN_EXCERPT_TEXT = 8
_MATCHED_EXCERPT_LIMIT = 720
_FRONTMATTER = re.compile(
    r"\A---[ \t]*\r?\n.*?^(?:---|\.\.\.)[ \t]*(?:\r?\n|$)", re.MULTILINE | re.DOTALL
)
_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_REFERENCES = re.compile(
    r"(?:sources?(?: consulted)?|references?|related (?:articles|concepts)|backlinks?"
    r"|источники|ссылки|связанные (?:статьи|концепции))",
    re.IGNORECASE,
)
_SEPARATOR_LINE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_FENCE_RUNS = re.compile(r"\x60{3,}|~{3,}")
_CODE_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class _Article:
    header: str
    content: str
    fence: str
    fragment: str = ""

    @property
    def overhead(self) -> int:
        # Include the inter-article separator here, then credit back the last one.
        return len(self.header) + 2 * len(self.fence) + len("markdown\n\n") + len(_SEPARATOR)

    @property
    def minimum(self) -> int:
        return min(len(self.content), len(_EXCERPT) + _MIN_EXCERPT_TEXT)


def _load_article(path: Path, knowledge_dir: Path, fragment: str) -> _Article:
    name = path.relative_to(knowledge_dir).as_posix().replace("\n", r"\n").replace("\r", r"\r")
    content = path.read_text(encoding="utf-8")
    fences = {chr(96): 2, "~": 2}
    for match in _FENCE_RUNS.finditer(content):
        run = match[0]
        fences[run[0]] = max(fences[run[0]], len(run))
    delimiter = min(fences, key=fences.__getitem__)
    # Ellipsis and clipping cannot create a longer delimiter than the source.
    fence = delimiter * (fences[delimiter] + 1)
    return _Article(f"### {name}\n", content, fence, fragment)


def _fair_shares(sizes: list[int], budget: int) -> list[int]:
    """Allocate equal shares until smaller articles fit, then redistribute the rest."""
    shares = sizes.copy()
    ordered = sorted(range(len(sizes)), key=lambda index: sizes[index])
    for position, index in enumerate(ordered):
        remaining = len(sizes) - position
        share, extra = divmod(budget, remaining)
        if sizes[index] <= share:
            budget -= sizes[index]
            continue
        for offset, slot in enumerate(sorted(ordered[position:])):
            shares[slot] = share + (offset < extra)
        break
    return shares


def _prose(content: str) -> tuple[str, list[tuple[str, str]]]:
    content = content.removeprefix("\ufeff")
    header = _FRONTMATTER.match(content)
    metadata = {}
    body = content
    if header:
        body = content[header.end() :]
        try:
            metadata, _ = _frontmatter(header[0])
        except IndexMetadataError:
            pass

    h1 = H1.search(body)
    title = metadata.get("title")
    if not isinstance(title, str) or not title.strip():
        title = h1[1] if h1 else ""
    summary = metadata.get("summary")
    overview = "\n".join(
        value.strip() for value in (title, summary) if isinstance(value, str) and value.strip()
    )

    paragraphs = []
    lines = []
    references_level = 0
    section = ""
    fence = ""
    for line in [*body.splitlines(), ""]:
        delimiter = _CODE_FENCE.fullmatch(line)
        if fence:
            if delimiter and delimiter[1].startswith(fence) and not delimiter[2].strip():
                fence = ""
            continue
        heading = _HEADING.fullmatch(line)
        if (not line.strip() or heading or delimiter) and lines:
            paragraph = "\n".join(lines)
            while len(paragraph) > 500:
                end = max(paragraph.rfind("\n", 350, 501), paragraph.rfind(" ", 350, 501))
                end = 500 if end < 0 else end
                paragraphs.append((section, paragraph[:end]))
                paragraph = paragraph[end:].lstrip("\n ")
            if paragraph:
                paragraphs.append((section, paragraph))
            lines.clear()
        if delimiter:
            fence = delimiter[1]
        elif heading:
            level = len(heading[1])
            if references_level and level > references_level:
                continue
            references_level = level if _REFERENCES.fullmatch(heading[2]) else 0
            section = line if level > 1 else ""
        elif not references_level and line.strip() and not _SEPARATOR_LINE.fullmatch(line):
            lines.append(line)
    return overview, paragraphs


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    end = limit - 1
    word_end = text.rfind(" ", end * 3 // 4, end)
    if word_end != -1:
        end = word_end
    return text[:end].rstrip() + "…"


def _excerpt(content: str, terms: set[str], budget: int, fragment: str = "") -> str:
    overview, paragraphs = _prose(content)

    def overlap(index: int) -> int:
        return len(terms.intersection(_WORD.findall(" ".join(paragraphs[index]).casefold())))

    if budget < 80:
        if fragment:
            return _clip(fragment, budget)
        if paragraphs:
            best = max(range(len(paragraphs)), key=overlap)
            if overlap(best):
                return _clip("\n".join(filter(None, paragraphs[best])), budget)
        intro = paragraphs[0][1] if paragraphs else "(No prose available.)"
        return _clip(overview or intro, budget)

    pieces = []
    preferred = ""
    preferred_parts = []
    if fragment:
        # Leave room for other passages when the best section itself needs clipping.
        preferred = _clip(fragment, min(budget, max(150, budget // 2)))
        pieces.append(preferred)
        _, parts = _prose(preferred.rstrip("…"))
        preferred_parts = [" ".join(passage.split()) for _, passage in parts]

    overview_room = budget // 3
    if preferred:
        overview_room = min(overview_room, budget - len(preferred) - len(_GAP))
    if overview and overview_room >= _MIN_EXCERPT_TEXT and overview not in preferred:
        pieces.append(_clip(overview, overview_room))

    def already_in_fragment(passage: str) -> bool:
        normalized = " ".join(passage.split())
        return any(
            normalized in part or (len(part) >= 24 and part in normalized)
            for part in preferred_parts
        )

    selected = {}
    used = len(_GAP.join(pieces))
    # Preserve the introduction in lexical excerpts. For semantic excerpts,
    # let the other paragraphs compete for the remaining space.
    indices = sorted(
        (
            index
            for index in range(0 if fragment else 1, len(paragraphs))
            if not already_in_fragment(paragraphs[index][1])
        ),
        key=overlap,
        reverse=True,
    )
    order = indices if fragment or not paragraphs else [0, *indices]
    for index in order:
        section, passage = paragraphs[index]
        gap = len(_GAP) if pieces or selected else 0
        room = budget - used - gap - (len(section) + 1 if section else 0)
        if index == 0 and indices and not fragment:
            room = min(room, budget // 4)
        if room < _MIN_EXCERPT_TEXT:
            continue
        snippet = _clip(passage, room)
        selected[index] = snippet
        used += gap + len(snippet) + (len(section) + 1 if section else 0)

    previous_section = preferred.partition("\n")[0]
    for index, snippet in sorted(selected.items()):
        section = paragraphs[index][0]
        pieces.append(
            f"{section}\n{snippet}" if section and section != previous_section else snippet
        )
        previous_section = section
    return _GAP.join(pieces) or "(No prose available.)"


def best_excerpt(content: str, query: str) -> str:
    """Pick a focused passage for retrieval and local reranking."""
    terms = set(re.findall(r"[^\W_]+", query.casefold()))
    overview, paragraphs = _prose(content)
    passages = ["\n".join(filter(None, (heading, paragraph))) for heading, paragraph in paragraphs]

    def overlap(passage: str) -> int:
        return len(terms.intersection(re.findall(r"[^\W_]+", passage.casefold())))

    best = max(passages, key=overlap, default=overview)
    if overlap(best):
        return _clip(best, _MATCHED_EXCERPT_LIMIT)

    # Fall back to the full article for terms in code and other non-prose sections.
    for match in re.finditer(r"[^\W_]+", content):
        if match[0].casefold() in terms:
            start = max(0, match.start() - _MATCHED_EXCERPT_LIMIT // 3)
            return ("…" if start else "") + _clip(
                content[start:].strip(), _MATCHED_EXCERPT_LIMIT - 1
            )
    return _clip(best or content.strip(), _MATCHED_EXCERPT_LIMIT)


def render_related_context(
    related: list[Path],
    knowledge_dir: Path,
    log_text: str,
    max_chars: int = 60_000,
    *,
    fragments: dict[Path, str] | None = None,
) -> str:
    """Pack ranked articles and labeled excerpts into a shared character budget."""
    if max_chars <= 0:
        return ""
    fragments = fragments or {}
    articles = []
    for path in related:
        if not path.is_file() or not path.is_relative_to(knowledge_dir):
            continue
        if not path.resolve().is_relative_to(knowledge_dir.resolve()):
            continue
        try:
            article = _load_article(path, knowledge_dir, fragments.get(path, ""))
        except (OSError, UnicodeError):
            continue
        if article.content.strip():
            articles.append(article)
    budget = max_chars + len(_SEPARATOR)
    selected = set()
    # With a tiny budget, choose the largest number of complete headers and snippets.
    # Equal minimum costs prefer the higher-ranked article.
    for index in sorted(
        range(len(articles)), key=lambda index: articles[index].overhead + articles[index].minimum
    ):
        article = articles[index]
        cost = article.overhead + article.minimum
        if cost > budget:
            break
        selected.add(index)
        budget -= cost

    included = [article for index, article in enumerate(articles) if index in selected]
    quotas = _fair_shares(
        [len(article.content) for article in included],
        budget + sum(article.minimum for article in included),
    )
    terms = set(_WORD.findall(log_text.casefold()))
    blocks = []
    for article, quota in zip(included, quotas, strict=True):
        shortened = quota < len(article.content)
        content = (
            _excerpt(article.content, terms, quota - len(_EXCERPT), article.fragment)
            if shortened
            else article.content
        )
        marker = _EXCERPT if shortened else ""
        blocks.append(
            f"{article.header}{marker}{article.fence}markdown\n{content}\n{article.fence}"
        )
    return _SEPARATOR.join(blocks)
