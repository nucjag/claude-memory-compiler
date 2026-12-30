"""Section passage extraction, ranking and incremental vector reuse."""

import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


class Encoder:
    fingerprint = "sections-test"

    def __init__(self):
        self.calls = []

    @staticmethod
    def passage_chunks(prefix, text):
        return text.split(" <chunk> ")

    def encode(self, texts, *, query=False):
        self.calls.append((texts, query))
        return [
            [*([1.0, 0.0] if "needle" in text else [0.0, 1.0]), *([0.0] * 1022)] for text in texts
        ]


@pytest.fixture
def section_wiki(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import config
    import semantic

    encoder = Encoder()
    monkeypatch.setattr(semantic, "_load_encoder", lambda: encoder)
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path / "wiki")
    monkeypatch.setenv("CLAUDE_WIKI_SECTION_CACHE_DIR", str(tmp_path / "section-cache"))
    return semantic, encoder, config.ROOT_DIR


def test_search_uses_original_best_late_section_and_skips_references(section_wiki):
    semantic, encoder, root = section_wiki
    a, b = root / "a.md", root / "b.md"
    text = """---
title: An entry
summary: A short summary
aliases: [alternate name]
sources: [daily/not-indexed.md]
---
# Subject
Unrelated introduction.

## Sources:
### Nested
needle in source list

## Implementation
Outside the matching passage. <chunk> **needle** and original [Markdown](https://example.test).
"""
    assert semantic.rank_sections({b: "## Sources\nneedle", a: text}, "needle") == [
        (a, "## Implementation\n**needle** and original [Markdown](https://example.test)."),
    ]
    assert any(
        "An entry\nA short summary\nalternate name\n## Implementation\n" in sample
        for sample in encoder.calls[0][0]
    )
    assert all("needle in source list" not in sample for sample in encoder.calls[0][0])


def test_section_cache_reuses_unchanged_passages_and_prunes(section_wiki):
    semantic, encoder, root = section_wiki
    a = root / "a.md"
    text = "## First\nneedle one.\n## Second\nneedle two."
    assert semantic.warm_sections({a: text}) == 2
    cache = semantic._sections_cache_path()
    payload = json.loads(cache.read_text())
    assert cache.stat().st_mode & 0o777 == 0o600
    assert "needle" not in cache.read_text()
    assert str(root) not in cache.read_text()
    assert len(payload["articles"]) == 3
    encoder.calls.clear()

    changed = {a: text.replace("needle two", "needle three")}
    assert semantic.warm_sections(changed) == 2
    assert encoder.calls == [
        (
            ["A\nneedle one. needle three.", "A\n## Second\nneedle three."],
            False,
        )
    ]
    current = json.loads(cache.read_text())["articles"]
    assert len(current.keys() & payload["articles"].keys()) == 1

    assert semantic.rank_sections({}, "needle") == []
    assert not cache.exists()


def test_headings_inside_fences_stay_in_the_section(section_wiki):
    semantic, _, root = section_wiki
    article = root / "a.md"
    body = "## Implementation\n````sh\n## Sources\necho needle\n````\n## Elsewhere\nOther"
    assert semantic.rank_sections({article: body}, "needle") == [
        (article, "## Implementation\n````sh\n## Sources\necho needle\n````")
    ]


def test_passage_chunks_reserve_prefix_and_keep_the_end(section_wiki):
    import local_bge

    class Tokenizer:
        @staticmethod
        def encode(text, *, add_special_tokens):
            assert not add_special_tokens
            return SimpleNamespace(
                offsets=[match.span() for match in re.finditer(r"\S+", text)][:256]
            )

    encoder = object.__new__(local_bge.LocalBGEEncoder)
    encoder._tokenizer = Tokenizer()
    prefix = "Context for the article\n"
    words = [f"слово{i}" for i in range(600)]
    chunks = encoder.passage_chunks(prefix, " ".join(words))
    assert len(chunks) == 3
    assert set().union(*(set(chunk.split()) for chunk in chunks)) == set(words)
    assert all(len((prefix + chunk).split()) <= 254 for chunk in chunks)
    assert chunks[-1].endswith(words[-1])


def test_section_ranking_fuses_matches_and_keeps_excerpt(section_wiki, monkeypatch):
    semantic, encoder, root = section_wiki
    a, b, c, d = (root / f"{name}.md" for name in "abcd")
    texts = {
        a: "## First\nFirst paragraph.\n## Best\nSecond paragraph.",
        b: "## Best\nSection signal.",
        c: "## Best\nBoth signals.",
        d: "## Best\nWeak signals.",
    }
    levels = {
        "A": (0.97, 0.1),
        "B": (0.1, 0.92),
        "C": (0.75, 0.75),
        "D": (0.1, 0.1),
    }

    def encode(passages, *, query=False):
        scores = []
        for passage in passages:
            if query:
                scores.append(1.0)
            else:
                general, section = levels[passage[0]]
                scores.append(
                    general if "##" not in passage else section if "## Best" in passage else 0
                )
        return [[score, math.sqrt(1 - score * score), *([0.0] * 1022)] for score in scores]

    monkeypatch.setattr(encoder, "encode", encode)
    assert semantic.rank_sections(texts, "needle") == [
        (c, "## Best\nBoth signals."),
        (a, "## Best\nSecond paragraph."),
        (b, "## Best\nSection signal."),
    ]


@pytest.mark.parametrize("same_hash", [True, False])
def test_section_warming_reuses_verified_general_vector(section_wiki, same_hash):
    semantic, encoder, root = section_wiki
    a = root / "a.md"
    text = "## First\nneedle.\n## Sources\nOld reference."
    semantic.duplicate_pairs({a: text})
    legacy = semantic._cache_path()
    original = legacy.read_bytes()
    encoder.calls.clear()

    new_text = text if same_hash else text.replace("Old reference", "New reference")
    assert semantic.warm_sections({a: new_text}) == 1
    encoded = ["A\n## First\nneedle."]
    if not same_hash:
        encoded.insert(0, "A\nneedle.")
    assert encoder.calls == [(encoded, False)]
    assert legacy.read_bytes() == original
    encoder.calls.clear()
    assert semantic.warm_sections({a: new_text}) == 1
    assert encoder.calls == []


def test_existing_section_cache_only_needs_general_vector(section_wiki):
    semantic, encoder, root = section_wiki
    article = root / "a.md"
    texts = {article: "## First\nneedle.\n## Second\nOther detail."}
    assert semantic.warm_sections(texts) == 2
    cache = semantic._sections_cache_path()
    full = cache.read_text()
    legacy = json.loads(full)
    general = semantic._article_text(article, texts[article])
    del legacy["articles"][hashlib.sha256(general.encode()).hexdigest()]
    cache.write_text(json.dumps(legacy))
    encoder.calls.clear()

    assert semantic.warm_sections(texts) == 2
    assert encoder.calls == [([general], False)]
    assert json.loads(cache.read_text()) == json.loads(full)
