"""Topic splitting preserves the original daily Markdown exactly."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from topics import MAX_PASSES, propose_topic_merges, split_topics


def test_one_story_keeps_short_sessions_and_flush_acknowledgments_together():
    diary = (
        "# Daily Log\n\n## Sessions\n\n### K10.9 — Консолидация\n\n"
        "Доступ. K10.10 и K10.11 требуют синхронизации.\n\n"
        "## Memory Maintenance\n\n### Session (00:43)\n\n"
        "**Context:** K10.9 — пересылки в Telegram.\n\n"
        "### Memory Flush (00:51)\n\nFLUSH_OK - Nothing worth saving from this session\n\n"
        "### Session (01:16)\n\n**Context:** Подготовка K10-9 к слиянию.\n"
    )
    assert split_topics(diary) == [diary]


def test_unrelated_headings_split_without_separating_code_or_flush_acknowledgments():
    first = (
        "# Daily Log\n\n## Backups\n\nSQLite write-ahead log snapshots.\n\n"
        "```markdown\n## Fake heading\n### Session (23:20)\n```\n\n"
        "### Memory Flush (23:37)\n\nFLUSH_OK - Nothing worth saving from this session\n\n"
    )
    second = "## Botany\n\nOrchid cultivation requires ventilation."
    assert split_topics(first + second) == [first, second]


def test_unrelated_sections_have_bounded_passes_without_loss():
    diary = "".join(
        f"## Story K10.{i}\r\n\r\nA distinct story.\r\n\r\n" for i in range(1, 11)
    )
    parts = split_topics(diary)
    assert len(parts) == MAX_PASSES
    assert "".join(parts) == diary
    assert parts == split_topics(diary)


def test_propose_merges_adjacent_explicit_decisions_and_preserves_bytes():
    first = (
        "## Session (00:10)\n\n**Context:** K10.11 — resume compilation after failure.\n\n"
        "Reopen the confirmed cursor before continuing.\n\n"
    )
    second = (
        "## Session (00:20)\n\n### Decisions Made\n"
        "- K10.11: retry every unverified topic after a failed publication.\n"
    )
    diary = first + second

    assert len(split_topics(diary)) == 2
    merged = propose_topic_merges(diary, max_topic_chars=len(diary))
    assert merged == [diary]
    assert "".join(merged) == diary
    assert len(propose_topic_merges(diary, max_topic_chars=len(diary) - 1)) == 2


def test_propose_does_not_merge_mentions_or_exceed_topic_budget():
    first = "## Garden\n\n### Key Exchanges\n- K10.11 needs airflow around orchids.\n\n"
    second = "## Ledger\n\n### Key Exchanges\n- K10.11 requires quarterly invoices.\n"
    diary = first + second

    assert len(propose_topic_merges(diary, max_topic_chars=len(diary))) == 2
    with pytest.raises(ValueError, match="max_topic_chars must be positive"):
        propose_topic_merges(diary, max_topic_chars=0)


def test_propose_requires_one_unambiguous_primary_story_across_boundary():
    first = (
        "## Garden\n\n**Context:** K10.11 — orchid airflow.\n\n"
        "### Decisions Made\n- K10.12 is a dependency, not the topic.\n\n"
    )
    second = (
        "## Ledger\n\nInvoice indexing follows a separate workflow.\n\n"
        "### Decisions Made\n- K10.11: keep the index local.\n\n"
    )
    third = (
        "## Botany\n\nGreenhouse humidity needs weekly readings.\n\n"
        "### Decisions Made\n- K10.12: log humidity weekly.\n"
    )
    diary = first + second + third

    assert propose_topic_merges(diary, max_topic_chars=len(diary)) == [first, second, third]
