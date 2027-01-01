"""Split a daily Markdown log into a bounded number of topical passes."""

from __future__ import annotations

import re
from itertools import pairwise

MAX_PASSES = 4

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_SESSION = re.compile(r"^session\b(?:\s*\(\d{1,2}:\d{2}\))?(?:\s*[-–—:]\s*)?", re.IGNORECASE)
_STORY = re.compile(r"\b([a-z]\d+)\s*[.-]\s*(\d+)\b", re.IGNORECASE)
_CONTEXT = re.compile(r"^ {0,3}\*{0,2}context:\*{0,2}[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
_WRAPPERS = {"sessions", "memory maintenance"}
_FIELDS = {
    "context", "key exchanges", "decisions made", "lessons learned", "action items",
}
_BOILERPLATE = re.compile(
    r"<!--.*?-->|\*\*(?:context|key exchanges|decisions made|lessons learned|action items):\*\*",
    re.IGNORECASE | re.DOTALL,
)


def _units(text: str) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    title = ""
    lines: list[str] = []
    fence = ""
    has_content = False
    in_section = False

    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        marker = _FENCE.match(stripped)
        if marker:
            delimiter, suffix = marker.groups()
            if not fence:
                fence = delimiter
            elif delimiter[0] == fence[0] and len(delimiter) >= len(fence) and not suffix.strip():
                fence = ""
            lines.append(line)
            has_content = True
            continue

        heading = _HEADING.match(stripped) if not fence else None
        if heading and len(heading[1]) in {2, 3}:
            label = heading[2].casefold().rstrip(":")
            if label.startswith("memory flush ("):
                lines.append(line)
                continue
            if label not in _WRAPPERS | _FIELDS:
                if has_content and in_section:
                    units.append((title, "".join(lines)))
                    lines = []
                title = _SESSION.sub("", label)
                has_content = False
                in_section = True
            elif label in _WRAPPERS and has_content and in_section:
                units.append((title, "".join(lines)))
                lines = []
                title = ""
                has_content = False
                in_section = False
        elif (
            stripped.strip() and (not heading or len(heading[1]) > 3)
            and not stripped.lstrip().startswith("FLUSH_OK")
        ):
            has_content = True

        lines.append(line)

    if has_content or not units:
        units.append((title, "".join(lines)))
    else:
        previous_title, previous_text = units[-1]
        units[-1] = previous_title, previous_text + "".join(lines)
    return units


def _story_ids(title: str, text: str) -> set[tuple[str, str]]:
    # Mentions elsewhere may be dependencies or follow-ups for the actual topic.
    context = _CONTEXT.search(text)
    return set(_STORY.findall(f"{title} {context[1] if context else ''}".casefold()))


def _cohesion(left: tuple[str, str], right: tuple[str, str]) -> float:
    left_title, left_text = left
    right_title, right_text = right
    left_stories = _story_ids(left_title, left_text)
    right_stories = _story_ids(right_title, right_text)
    if left_stories and right_stories:
        return 1.0 if left_stories & right_stories else 0.0
    if left_title and left_title == right_title:
        return 1.0

    left_words, right_words = (
        set(_WORD.findall(_BOILERPLATE.sub("", text).casefold()))
        for text in (left_text, right_text)
    )
    overlap = left_words & right_words
    if len(overlap) < 2:
        return 0.0
    return len(overlap) / min(len(left_words), len(right_words))


def split_topics(log_text: str) -> list[str]:
    """Return chronological slices whose concatenation exactly recovers the source."""
    units = _units(log_text)
    boundaries = [
        (score, i)
        for i, (left, right) in enumerate(pairwise(units), start=1)
        if (score := _cohesion(left, right)) < 0.35
    ]
    # Keep the strongest shifts. Equal candidates spread cuts across the diary.
    span = len(units) / MAX_PASSES
    cuts = sorted(
        i for _, i in sorted(boundaries, key=lambda x: (x[0], abs(x[1] / span - round(x[1] / span))))[
            : MAX_PASSES - 1
        ]
    )
    parts = []
    start = 0
    for end in [*cuts, len(units)]:
        parts.append("".join(text for _, text in units[start:end]))
        start = end
    return parts


def _topic_story_evidence(
    text: str,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Return explicit topic IDs and the subset stated as decisions."""
    active = False
    primary: set[tuple[str, str]] = set()
    decisions: set[tuple[str, str]] = set()
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading and len(heading[1]) in {2, 3}:
            primary.update(_STORY.findall(heading[2].casefold()))
            label = heading[2].casefold().strip(" *:")
            active = label == "decisions made"
            continue
        context = _CONTEXT.match(line)
        if context:
            primary.update(_STORY.findall(context[1].casefold()))
        field = re.match(
            r"^ {0,3}\*{0,2}decisions made:\*{0,2}(?:\s|$)", line, re.IGNORECASE
        )
        if field:
            active = True
            decisions.update(_STORY.findall(line[field.end():].casefold()))
        elif re.match(
            r"^ {0,3}\*{0,2}(?:context|key exchanges|lessons learned|action items):",
            line,
            re.IGNORECASE,
        ):
            active = False
        elif active:
            decisions.update(_STORY.findall(line.casefold()))
    primary.update(decisions)
    return primary, decisions


def propose_topic_merges(log_text: str, *, max_topic_chars: int) -> list[str]:
    """Propose only bounded adjacent merges with a shared explicit decision ID."""
    if max_topic_chars <= 0:
        raise ValueError("max_topic_chars must be positive")
    parts = split_topics(log_text)
    if len(parts) < 2:
        return parts

    merged: list[str] = []
    topic_ids: list[set[tuple[str, str]]] = []
    decision_ids: list[set[tuple[str, str]]] = []
    for part in parts:
        ids, decisions = _topic_story_evidence(part)
        if (
            merged
            and len(ids) == 1
            and ids == topic_ids[-1]
            and bool(decisions | decision_ids[-1])
            and len(merged[-1]) + len(part) <= max_topic_chars
        ):
            merged[-1] += part
            decision_ids[-1].update(decisions)
        else:
            merged.append(part)
            topic_ids.append(ids)
            decision_ids.append(decisions)
    return merged
