"""Build and validate the knowledge index from article metadata."""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import config
import yaml
from utils import index_write_lock, list_all_knowledge_articles

INDEX_MARKER = "<!-- Generated from article frontmatter by wiki_index.py. -->"
TABLE_HEADER = "| Article | Summary | Compiled From | Updated |"
TABLE_RULE = "|---------|---------|---------------|---------|"
H1 = re.compile(r"^ {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)
ROW_LINK = re.compile(r"^\|\s*\[\[(.+?)\]\]\s*\|")
TABLE_SEPARATOR = re.compile(r"\|(?:\s*:?-+:?\s*\|)+")


class IndexMetadataError(ValueError):
    """An article has invalid index metadata."""


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            keys = set()
            for key_node, _ in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    key = "<<"
                else:
                    key = self.construct_object(key_node, deep=deep)
                try:
                    if key in keys:
                        raise IndexMetadataError(
                            f"Duplicate YAML key {key!r} on line {key_node.start_mark.line + 2}"
                        )
                    keys.add(key)
                except TypeError:
                    # SafeLoader reports unhashable keys as invalid YAML.
                    continue
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class Article:
    title: str
    summary: str
    section: str
    sources: str
    updated: str
    aliases: tuple[str, ...]


def _frontmatter(content: str) -> tuple[dict, str]:
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, content
    for end, line in enumerate(lines[1:], 1):
        if line.rstrip(" \t") in {"---", "..."}:
            try:
                metadata = yaml.load("\n".join(lines[1:end]), Loader=_UniqueKeyLoader)
            except IndexMetadataError:
                raise
            except (yaml.YAMLError, ValueError) as exc:
                raise IndexMetadataError(f"Invalid YAML frontmatter: {exc}") from exc
            if metadata is None:
                metadata = {}
            if not isinstance(metadata, dict):
                raise IndexMetadataError("YAML frontmatter must be a mapping")
            return metadata, "\n".join(lines[end + 1 :])
    raise IndexMetadataError("YAML frontmatter is missing its closing delimiter")


def _text(metadata: dict, field: str, default: str = "") -> str:
    value = metadata.get(field)
    if value is None:
        return default
    if field in {"updated", "filed"} and isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        raise IndexMetadataError(f"{field} must be a string")
    return value.strip()


def _text_list(metadata: dict, field: str) -> tuple[str, ...]:
    value = metadata.get(field)
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise IndexMetadataError(f"{field} must be a list of strings or a string")
    return tuple(item.strip() for item in value if item.strip())


def _display_name(slug: str) -> str:
    return re.sub(r"[-_]+", " ", slug).title()


def _read_article(path: Path, relative: Path) -> Article:
    metadata, body = _frontmatter(path.read_text(encoding="utf-8-sig"))
    heading = H1.search(body)
    title = _text(metadata, "title") or (heading[1] if heading else _display_name(path.stem))
    sources = _text_list(metadata, "sources")
    updated = _text(metadata, "updated")
    if relative.parts[0] == "qa":
        sources = sources or _text_list(metadata, "consulted")
        updated = updated or _text(metadata, "filed")
    return Article(
        title=title,
        summary=_text(metadata, "summary") or title,
        section=_text(metadata, "index_section", _display_name(relative.parent.name)),
        sources=", ".join(sources),
        updated=updated,
        aliases=_text_list(metadata, "aliases"),
    )


def _issue(severity: str, check: str, file: str, detail: str) -> dict[str, str]:
    return {"severity": severity, "check": check, "file": file, "detail": detail}


def _collect() -> tuple[set[str], dict[str, Article], list[dict[str, str]]]:
    targets = set()
    articles = {}
    issues = []
    root = config.KNOWLEDGE_DIR.resolve()
    for path in list_all_knowledge_articles():
        if not path.resolve().is_relative_to(root) or not path.is_file():
            continue
        relative = path.relative_to(config.KNOWLEDGE_DIR)
        target = relative.with_suffix("").as_posix()
        targets.add(target)
        try:
            articles[target] = _read_article(path, relative)
        except IndexMetadataError as exc:
            issues.append(_issue("error", "index_metadata", relative.as_posix(), str(exc)))
    return targets, articles, issues


def _cell(value: str) -> str:
    return " ".join(value.splitlines()).replace("\\", "\\\\").replace("|", r"\|")


def _render(articles: dict[str, Article]) -> str:
    sections = defaultdict(list)
    for target in sorted(articles):
        article = articles[target]
        sections[article.section].append(
            f"| [[{_cell(target)}]] | {_cell(article.summary)} | "
            f"{_cell(article.sources)} | {_cell(article.updated)} |"
        )
    parts = ["# Knowledge Base Index", "", INDEX_MARKER]
    for section in sorted(sections, key=lambda value: (value.casefold(), value)):
        parts.append("")
        if section:
            parts.extend((f"## {' '.join(section.splitlines())}", ""))
        parts.extend((TABLE_HEADER, TABLE_RULE, *sections[section]))
    return "\n".join(parts) + "\n"


def _index_path() -> Path:
    root = config.KNOWLEDGE_DIR
    if not root.resolve().is_relative_to(root.parent.resolve()):
        raise IndexMetadataError("Knowledge directory points outside the wiki")
    index = root / "index.md"
    if index.is_symlink():
        raise IndexMetadataError("index.md must be a regular file")
    return index


def rebuild_index() -> bool:
    """Atomically update index.md only if its rendered contents differ."""
    index = _index_path()
    _, articles, issues = _collect()
    if issues:
        raise IndexMetadataError(
            "\n".join(f"{issue['file']}: {issue['detail']}" for issue in issues)
        )
    rendered = _render(articles).encode("utf-8")
    try:
        if index.read_bytes() == rendered:
            return False
        mode = stat.S_IMODE(index.stat().st_mode)
    except FileNotFoundError:
        mode = 0o644
    index.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=index.parent, prefix=".index-", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(rendered)
            output.close()
            temporary.chmod(mode)
            os.replace(temporary, index)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def check_index() -> list[dict[str, str]]:
    """Report invalid article metadata, name collisions, and index row errors."""
    try:
        index = _index_path()
    except IndexMetadataError as exc:
        return [_issue("error", "index_metadata", "index.md", str(exc))]
    targets, articles, issues = _collect()
    names = defaultdict(set)
    for target, article in articles.items():
        for name in (article.title, *article.aliases):
            names[" ".join(name.split()).casefold()].add(target)
    for name, owners in sorted(names.items()):
        if len(owners) > 1:
            issues.append(
                _issue(
                    "warning",
                    "index_name_collision",
                    "index.md",
                    f"Name {name!r} is shared by: {', '.join(sorted(owners))}",
                )
            )

    try:
        data = index.read_bytes()
    except FileNotFoundError:
        return [*issues, _issue("error", "index_missing", "index.md", "Index file is missing")]
    content = data.decode("utf-8-sig")
    if (
        INDEX_MARKER in content.splitlines()
        and not any(issue["check"] == "index_metadata" for issue in issues)
        and data != _render(articles).encode("utf-8")
    ):
        issues.append(
            _issue(
                "error", "index_stale", "index.md", "Generated index differs from article metadata"
            )
        )

    rows: Counter[str] = Counter()
    for number, line in enumerate(content.splitlines(), 1):
        line = line.strip()
        if link := ROW_LINK.match(line):
            target = re.sub(r"\\([\\|])", r"\1", link[1])
            if target not in targets:
                target = target.partition("|")[0].removesuffix(".md")
            rows[target] += 1
        elif line.startswith("|") and line != TABLE_HEADER and not TABLE_SEPARATOR.fullmatch(line):
            issues.append(
                _issue("error", "index_extra", "index.md", f"Unexpected table row at line {number}")
            )
    for target in sorted(targets - rows.keys()):
        issues.append(_issue("error", "index_missing", "index.md", f"Missing row for [[{target}]]"))
    for target, count in sorted(rows.items()):
        if count > 1:
            issues.append(
                _issue(
                    "error", "index_duplicate", "index.md", f"[[{target}]] appears in {count} rows"
                )
            )
        if target not in targets:
            issues.append(_issue("error", "index_extra", "index.md", f"Extra row for [[{target}]]"))
            if target != "index" and not (target == "log" and index.with_name("log.md").is_file()):
                issues.append(
                    _issue("error", "index_broken_link", "index.md", f"[[{target}]] does not exist")
                )
    return issues


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    from migrate_index import migrate_index

    try:
        _index_path()
        with index_write_lock():
            if migrate_index() > 0:
                raise IndexMetadataError(
                    "Legacy index contains metadata to preserve. "
                    "Run python scripts/migrate_index.py --apply before rebuilding."
                )
            changed = rebuild_index()
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Index updated" if changed else "Index is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
