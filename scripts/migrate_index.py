"""Copy descriptions from a legacy index into article frontmatter before rebuilding it."""

from __future__ import annotations

import argparse
import json
import re
import stat
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import config
import yaml
from utils import index_write_lock, list_all_knowledge_articles
from wiki_index import INDEX_MARKER


def _rows(text: str) -> dict[str, dict[str, str | list[str]]]:
    section = ""
    rows = {}
    at_start = True
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if at_start and line in {"# Knowledge Base Index", "# Index"}:
            at_start = False
            continue
        at_start = False
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith(("|", "[[")):
            raise ValueError(
                f"index.md:{number}: unexpected content. Move notes to articles and "
                "keep only the index title, section headings and article tables before retrying."
            )
        cells = [
            part.strip().replace(r"\|", "|")
            for part in re.split(r"(?<!\\)\|", line.removeprefix("|").removesuffix("|"))
        ]
        if cells == ["Article", "Summary", "Compiled From", "Updated"] or all(
            re.fullmatch(r":?-+:?", cell) for cell in cells
        ):
            continue
        link = re.fullmatch(r"\[\[([^\[\]|]+)\]\]", cells[0])
        if not link or len(cells) != 4:
            raise ValueError(f"index.md:{number}: ambiguous row")
        target = link[1].removesuffix(".md")
        if target in rows:
            raise ValueError(f"index.md:{number}: duplicate article {target}")
        values: dict[str, str | list[str]] = {"summary": cells[1], "index_section": section}
        if cells[2]:
            sources = re.split(r",\s*", cells[2])
            if not all(re.fullmatch(r"daily/[^,\s]+\.md", source) for source in sources):
                sources = [cells[2]]
            values["sources"] = sources
        if cells[3]:
            values["updated"] = cells[3]
        rows[target] = values
    return rows


def _with_metadata(text: str, values: dict[str, str | list[str]], *, qa: bool) -> str:
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    body = text.removeprefix(bom)
    opening = re.match(r"---[ \t]*(\r?\n|$)", body)
    metadata = {}
    if opening:
        closing = re.compile(r"^(?:---|\.\.\.)[ \t]*\r?$", re.MULTILINE).search(body, opening.end())
        if not closing:
            raise ValueError("unclosed YAML frontmatter")
        raw = body[opening.end() : closing.start()]
        node = yaml.compose(raw, Loader=yaml.SafeLoader)
        if node is not None:
            metadata = yaml.safe_load(raw)
            if not isinstance(metadata, dict) or len(metadata) != len(node.value):
                raise ValueError("expected YAML mapping without duplicate keys")
    newline = "\r\n" if "\r\n" in body else "\n"
    if qa:
        if "consulted" in metadata:
            values.pop("sources", None)
        if "filed" in metadata:
            values.pop("updated", None)
    new_fields = "".join(
        f"{key}: {json.dumps(value, ensure_ascii=False)}{newline}"
        for key, value in values.items()
        if key not in metadata
    )
    if not new_fields:
        return text
    if opening:
        updated = new_fields + raw
        if yaml.safe_load(updated) != values | metadata:
            raise ValueError("cannot safely extend YAML frontmatter")
        return bom + body[: opening.end()] + updated + body[closing.start() :]
    return f"{bom}---{newline}{new_fields}---{newline}{body}"


def _check_root() -> None:
    root = config.KNOWLEDGE_DIR
    if not root.resolve().is_relative_to(root.parent.resolve()):
        raise ValueError("Knowledge directory points outside the wiki")


def _check_snapshot(path: Path, expected: bytes) -> None:
    _check_root()
    if (
        path.is_symlink()
        or not path.resolve().is_relative_to(config.KNOWLEDGE_DIR.resolve())
        or path.read_bytes() != expected
    ):
        raise ValueError(f"{path} changed during migration. Inspect the edit and retry.")


def _replace(path: Path, original: bytes, data: bytes, index_data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        temp.write(data)
        temp.close()
        staged = Path(temp.name)
        staged.chmod(stat.S_IMODE(path.stat().st_mode))
        _check_snapshot(config.KNOWLEDGE_DIR / "index.md", index_data)
        _check_snapshot(path, original)
        staged.replace(path)


def migrate_index(*, apply: bool = False) -> int:
    """Validate the entire migration before writing any article. Return the change count."""
    _check_root()
    index = config.KNOWLEDGE_DIR / "index.md"
    if index.is_symlink():
        raise ValueError("index.md is a symlink. Replace it with a regular file before migrating.")
    if not index.exists():
        return 0
    index_data = index.read_bytes()
    text = index_data.decode("utf-8-sig")
    if INDEX_MARKER in text.splitlines():
        return 0
    rows = _rows(text)
    articles = {
        path.relative_to(config.KNOWLEDGE_DIR).with_suffix("").as_posix(): path
        for path in list_all_knowledge_articles()
    }
    changes = {}
    for target, fields in rows.items():
        path = articles.get(target)
        if (
            not path
            or path.is_symlink()
            or not path.resolve().is_relative_to(config.KNOWLEDGE_DIR.resolve())
        ):
            raise ValueError(f"index.md: missing or unsafe article {target}")
        original = path.read_bytes()
        try:
            updated = _with_metadata(
                original.decode("utf-8"), fields, qa=target.startswith("qa/")
            ).encode("utf-8")
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"{path}: {error}") from error
        if original != updated:
            changes[path] = (original, updated)
    if apply:
        for path, (original, updated) in changes.items():
            _replace(path, original, updated, index_data)
        _check_snapshot(index, index_data)
    return len(changes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write validated changes")
    args = parser.parse_args()
    try:
        if args.apply:
            with index_write_lock():
                count = migrate_index(apply=True)
        else:
            count = migrate_index()
    except (OSError, ValueError) as error:
        print(f"Index migration failed: {error}", file=sys.stderr)
        return 1
    print(f"{'Updated' if args.apply else 'Dry run, would update'} {count} article(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
