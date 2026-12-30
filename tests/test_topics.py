"""Topic splitting preserves the original daily Markdown exactly."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from topics import MAX_PASSES, split_topics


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
