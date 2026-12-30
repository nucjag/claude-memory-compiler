# LLM Personal Knowledge Base

**Your AI conversations compile themselves into a searchable knowledge base.**

> **Fork note:** this repository ([nucjag/claude-memory-compiler](https://github.com/nucjag/claude-memory-compiler)) is forked from upstream [coleam00/claude-memory-compiler](https://github.com/coleam00/claude-memory-compiler) and is adapted for the sdd-factory workflow: reads/writes `.sdd/context.md` and `.sdd/token-usage.log`, adds an OpenAI fallback provider (`llm_client.py`, `--provider-order`, `--openai-model`), two-pass index-guided `query.py`.

## Repository Integration Note (sdd-factory)

In this repository, this directory is the runtime/reference implementation.
The active memory vault is project-local and lives in:

- `.wiki/daily/`
- `.wiki/knowledge/`

Run commands with:

```bash
CLAUDE_WIKI_ROOT=.wiki CLAUDE_WIKI_TIMEZONE=Europe/Moscow \
uv run --directory .claude/wiki/claude-memory-compiler python scripts/<command>.py
```

Adapted from [Karpathy's LLM Knowledge Base](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) architecture, but instead of clipping web articles, the raw data is your own conversations with Claude Code. When a session ends (or auto-compacts mid-session), Claude Code hooks capture the conversation transcript and spawn a background process that uses the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk) to extract the important stuff - decisions, lessons learned, patterns, gotchas - and appends it to a daily log. You then compile those daily logs into structured, cross-referenced knowledge articles organized by concept. Retrieval uses a simple index file instead of RAG - no vector database, no embeddings, just markdown.

Anthropic has clarified that personal use of the Claude Agent SDK is covered under your existing Claude subscription (Max, Team, or Enterprise) - no separate API credits needed. Unlike OpenClaw, which requires API billing for its memory flush, this runs on your subscription.

## Quick Start

Tell your AI coding agent:

> "Clone https://github.com/coleam00/claude-memory-compiler into this project. Set up the Claude Code hooks so my conversations automatically get captured into daily logs, compiled into a knowledge base, and injected back into future sessions. Read the AGENTS.md for the full technical reference on how everything works."

The agent will:
1. Clone the repo and run `uv sync` to install dependencies
2. Copy `.claude/settings.json` into your project (or merge the hooks into your existing settings)
3. The hooks activate automatically next time you open Claude Code

From there, your conversations start accumulating. Compilation of the day's logs into knowledge articles is run explicitly: `uv run python scripts/compile.py` (in SDD, once per Story in `/wrap-up`). With `CLAUDE_WIKI_AUTO_COMPILE=1`, the first session flush after 6 PM local time triggers it automatically (upstream behavior).

## How It Works

```
Conversation -> SessionEnd/PreCompact hooks -> flush.py extracts knowledge
    -> daily/YYYY-MM-DD.md -> compile.py -> knowledge/concepts/, connections/, qa/
        -> SessionStart hook injects index into next session -> cycle repeats
```

- **Hooks** capture conversations automatically (session end + pre-compaction safety net)
- **flush.py** asks the configured provider what to save from each new part of the conversation, and, only with `CLAUDE_WIKI_AUTO_COMPILE=1`, triggers end-of-day compilation after 6 PM
- **compile.py** turns daily logs into organized concept articles with cross-references (triggered automatically or run manually)
- **query.py** answers questions using index-guided retrieval (no RAG needed at personal scale)
- **lint.py** checks index coverage, title and alias collisions, broken links, orphans, contradictions and staleness
- `lint.py` exit codes: `0` no errors (warnings are non-blocking), `1` wiki lint errors, `2` technical execution failure.
- Successful daily compilations are recorded by content hash in the tracked `.wiki/knowledge/compiled-daily.json` manifest; `wiki-memory freshness` checks that every current daily file matches it.

### Long sessions and resume

PreCompact and SessionEnd start a background worker. It reads new user and assistant
messages in order, skips Codex progress commentary and tool output, and sends up to
30,000 characters of conversation per request. A long session can trigger several
requests. Each successful part advances a local cursor for that session. After a
provider failure the next hook retries from the last saved part, provided the
transcript is still available. There is no periodic scan.

Keep `.runtime/flush-cursors/` under the wiki root when resuming sessions. The first
hook for a session without a cursor reads its available transcript from the beginning.
On resume the worker verifies the entire processed prefix of the transcript.
A changed prefix triggers a replay from the beginning. A legacy cursor can resume
directly only when its 256-byte check covered the whole processed prefix.
Otherwise the first run replays the transcript and may summarize older material
again.
Closed sessions are not automatically imported.

The worker prepares each daily update in the same directory and replaces the
file atomically. To add a prepared Markdown summary, run the following command
from the compiler directory with the same project and wiki roots as the hooks.

```bash
uv run python scripts/flush.py --append-daily < summary.md
```

This command reads UTF-8 from stdin, takes the same `.runtime/daily.lock` as the
background workers before reading the daily file, and prints the updated path.
It adds a Wrap-up section without invoking a model or compiling the wiki.
Direct appends and external editors bypass the lock and can lose changes
during a concurrent flush.

If the worker stops after writing a daily entry, the next worker checks the
pending write against the daily file before advancing its cursor. Keep the
runtime state together with the daily logs. A malformed cursor stops processing
for that session. Restore the cursor from a known good backup, or move it aside
to replay the transcript from the beginning and check for duplicate summaries.

An incomplete entry from an older worker may require manual recovery. If the
flush log reports a partial write, back up the affected daily file and the
pending state before inspecting the reported byte offset. Restore the daily
file to its last complete entry or recover the full interrupted write, then
retry the flush. Do not discard the pending state to bypass the check.

### Rebuild the catalog without an LLM

The catalog is generated from Markdown files under `knowledge/`. Only the top-level
`index.md` and `log.md` are excluded. Use the same project and wiki roots as for compile.
For an older wiki, review the metadata migration before deploying the new version.

```bash
uv run python scripts/migrate_index.py          # preview legacy metadata import
uv run python scripts/migrate_index.py --apply  # copy descriptions and sections into articles
uv run python scripts/wiki_index.py             # rebuild the catalog
uv run python scripts/lint.py --structural-only
```

Keep a backup of the old index until the migration has run. Compilation and
`query --file-back` also import legacy rows before the first rebuild. Article
metadata takes precedence over legacy values. Missing sources and dates are
imported from the old table. Malformed rows stop the import. Resolve the reported
problem and rerun it. The import preserves fields already written.

Compile, file-back, migration and rebuild share `.runtime/wiki-index.lock`.
Avoid editing articles manually during migration. A concurrent change detected
before replacement stops the import.
After migration edit
`summary`, `index_section`, `sources` and `updated` in article frontmatter.
A missing summary falls back to the article title. Use `index_section: ""` for
the table before the first section. Compilation and saved Q&A refresh the catalog
automatically. Rebuild it explicitly after moving or merging articles by hand.

Structural lint compares the catalog to the files on disk. It reports missing
rows, duplicate rows and stale targets as errors. Matching titles or aliases
are warnings. Review the sources before merging pages and redirect incoming links.
The compiler does not delete articles automatically.

## Key Commands

```bash
uv run python scripts/compile.py                    # compile new daily logs
uv run python scripts/query.py "question"            # ask the knowledge base
uv run python scripts/query.py "question" --file-back # ask + save answer back
uv run python scripts/lint.py                        # run health checks
uv run python scripts/lint.py --structural-only      # free structural checks only
uv run python scripts/lint.py --lint-structural      # alias of --structural-only
uv run python scripts/compile.py --timeout 120       # fail fast per provider
```

## Provider Fallback (Independent Modes)

`compile.py` and LLM-based parts of `lint.py` now support provider fallback to avoid hanging
when Claude quota/tokens are unavailable.

Default chain in this fork:

```text
codex,local
```

- `claude`: alternative provider for Claude Code credentials
- `openai`: optional alternative primary provider (default model `gpt-5.4`)
- `codex`: signed-in Codex CLI provider; uses ChatGPT plan limits, no API key required
- `local`: no remote call; `lint` degrades to structural checks, `compile` fails fast with clear error

Providers are tried in the specified order, then `local` reports failure if none succeeds.
Set `LLM_PROVIDER_ORDER=codex,local` to skip an exhausted Claude account.

ENV defaults:

```bash
export LLM_PROVIDER_ORDER=codex,local
export LLM_OPENAI_MODEL=gpt-5.4
export LLM_TIMEOUT_SECONDS=120
```

CLI overrides:

```bash
uv run python scripts/compile.py --provider-order claude,local --timeout 120
uv run python scripts/lint.py --provider-order claude,local --timeout 120
uv run python scripts/compile.py --provider-order openai,local --openai-model gpt-5.4 --timeout 120
uv run python scripts/compile.py --provider-order codex,local --timeout 300
```

`flush.py` and `query.py` also honor `LLM_PROVIDER_ORDER=codex,local`. Codex CLI must be
installed and signed in (`codex login status`). The Codex service invocation uses an
ephemeral session without user configuration or hooks. Compilation writes directly to the
project wiki and is verified by `compile.py` before its state is updated. Query file-back
uses workspace-write; ordinary queries and flush use read-only mode.

The Codex model is read from the project's `.wiki/config.toml`:

```toml
[llm]
codex_model = "gpt-5.6-sol"
```

`LLM_CODEX_MODEL` overrides this setting for one run. If neither is set, the default is
`gpt-5.6-sol`. The adapter passes the selected model with `codex exec --model`, because
`--ignore-user-config` excludes the user's Codex model setting.

## Why No RAG?

Karpathy's insight: at personal scale (50-500 articles), the LLM reading a structured `index.md` outperforms vector similarity. The LLM understands what you're really asking; cosine similarity just finds similar words. RAG becomes necessary at ~2,000+ articles when the index exceeds the context window.

## Technical Reference

See **[AGENTS.md](AGENTS.md)** for the complete technical reference: article formats, hook architecture, script internals, cross-platform details, costs, and customization options. AGENTS.md is designed to give an AI agent everything it needs to understand, modify, or rebuild the system.


## Local checks

Run tests inside the project environment so that the test runner can import PyYAML.

```bash
uv run --locked --with pytest python -m pytest -q
uv run --locked ruff check --no-fix .
```
