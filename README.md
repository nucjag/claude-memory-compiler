# LLM Personal Knowledge Base

**Your AI conversations compile themselves into a searchable knowledge base.**

> **Fork note:** this repository ([nucjag/claude-memory-compiler](https://github.com/nucjag/claude-memory-compiler)) is forked from upstream [coleam00/claude-memory-compiler](https://github.com/coleam00/claude-memory-compiler) and is adapted for the sdd-factory workflow: reads/writes `.sdd/context.md` and `.sdd/token-usage.log`, adds an OpenAI fallback provider (`llm_client.py`, `--provider-order`, `--openai-model`), shared local retrieval for compilation and questions.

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

Adapted from [Karpathy's LLM Knowledge Base](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) architecture, but instead of clipping web articles, the raw data is your own conversations with Claude Code. When a session ends (or auto-compacts mid-session), Claude Code hooks capture the conversation transcript and spawn a background process that uses the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk) to extract the important stuff - decisions, lessons learned, patterns, gotchas - and appends it to a daily log. You then compile those daily logs into structured, cross-referenced knowledge articles organized by concept. Questions and compilation share local retrieval over Markdown articles.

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
- **query.py** finds relevant passages locally and asks the configured model for a cited answer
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

## Local semantic search

`compile.py` and `query.py` share full-text BM25, direct references, linked pages
and optional local neural models. Retrieval runs on CPU. Writing articles and
answering questions still use your configured LLM provider.

### One-time setup

From the compiler checkout, install the optional dependencies and download the
two pinned files from [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3).
Run these commands in Bash. The encoder verifies both SHA-256 digests before use.

```bash
set -e
uv sync --locked --extra semantic --inexact
dir="$HOME/.cache/claude-memory-compiler/bge-m3"
mkdir -p "$dir"
base=https://huggingface.co/Xenova/bge-m3/resolve/4de13258303883538bd53b696b452bf8099f0858
for file in tokenizer.json onnx/model_quantized.onnx; do
  target="$dir/${file##*/}"
  curl --retry 3 -fsSL "$base/$file" -o "$target.part"
  mv "$target.part" "$target"
done
uv run --locked --extra semantic python -c 'import sys; sys.path.insert(0, "scripts"); from local_bge import load_encoder; load_encoder()'
```

Install the extra again if you recreate the environment. The model files are
shared by the local user. For each project, ignore `.wiki/.runtime/semantic-vectors.json`
in Git. This disposable cache holds relative paths, hashes and vectors. Treat it
as private. Unchanged articles reuse their vectors across runs. A model or
preprocessing change invalidates the cache.

### Optional local reranker

With the semantic extra installed, download the pinned cross-encoder once.
The loader verifies both files before inference. No model is downloaded at runtime.

```bash
set -e
dir="$HOME/.cache/claude-memory-compiler/bge-reranker-v2-m3"
mkdir -p "$dir"
base=https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/resolve/6f5ff65298512715a1e669753bc754d2bc8f367b
for file in tokenizer.json onnx/model_quantized.onnx; do
  target="$dir/${file##*/}"
  curl --retry 3 -fsSL "$base/$file" -o "$target.part"
  mv "$target.part" "$target"
done
```

### Behavior and checks

- Explicit wiki references have priority. The retrieval engine combines BM25
  with BGE-M3 section matches, expands links from leading pages and can rerank
  a bounded shortlist with BGE reranker v2 M3. Set `CLAUDE_WIKI_RERANK=0` to
  disable reranking or `CLAUDE_WIKI_SEMANTIC=0` for lexical retrieval.
  Missing models leave the lexical search usable.
- The encoder splits long sections into overlapping windows. The semantic
  ranking combines the best passage with a second ranking based on the article
  title, summary, aliases and introduction. The selected passage anchors the
  excerpt when the full article exceeds the available space. Vectors live
  under `~/.cache/claude-memory-compiler/sections/`, keyed by wiki root.
  Keep this cache private. The separate article cache is used by semantic lint.
- A daily log can produce up to four sequential passes at session or topic
  boundaries. Each pass searches independently and sees earlier edits. A day
  counts as compiled only after all passes succeed. This can increase provider
  calls and cost. A cohesive day can be processed in one pass. A retry with
  unchanged input resumes after the last locally confirmed pass. Inspect the
  last edits if a provider stopped before its pass could be checkpointed.
  If a later fragment changes during an interrupted day, a compatible plan
  can reuse the unchanged leading passes confirmed by the log. Processing
  resumes from the first changed or unconfirmed pass. A different pass
  count invalidates the earlier plan.
- The compilation prompt asks for the current decision, who agreed, the
  constraints and the reason for revising an earlier decision. It distinguishes
  proposals from approvals and plans from observed results. Cite the session
  heading or document when available and keep the daily source in metadata.
- Up to eight pages per compilation pass share 60,000 characters including
  formatting. Full short pages and marked excerpts share this budget. Open the
  original before editing or linking a page. The schema, catalog, paths and
  current daily fragment consume additional context.
- Run `uv run --locked --extra semantic python scripts/lint.py --semantic` with
  the project's wiki root set as above. This runs structural checks and local
  pair comparisons, skipping the LLM contradiction check. Pairs with cosine
  similarity of at least 0.82 are suggestions for manual review. This threshold
  was calibrated on one Russian and English wiki. A high score can also mean
  that two distinct articles cover related topics. Title and alias checks still
  run independently. The command never merges articles. A missing
  encoder returns exit code 2. Structural-only lint needs no model.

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

## Measuring retrieval

Use the same wiki root as for compilation. The following commands run locally,
without asking an LLM to write articles or answer questions.

```bash
uv run --locked --extra semantic python scripts/benchmark.py --warm
uv run --locked --extra semantic python scripts/benchmark.py --questions questions.jsonl
uv run --locked --extra semantic python scripts/benchmark.py --history /path/to/project --revision HEAD --limit 15
```

For a lexical baseline set `CLAUDE_WIKI_SEMANTIC=0` and leave
`CLAUDE_WIKI_RERANK` unset. With embeddings enabled, compare
`CLAUDE_WIKI_RERANK=0` against `CLAUDE_WIKI_RERANK=1`. The latter requires a
working reranker for benchmarking. Check the reported attempts, applied
rerankings and budget skips. Up to 12 candidates can be rescored. For long logs
the reranker uses the Context fields when available. Queries over 1,000
characters or 128 tokens skip this step. The initial retrieval still uses the
cleaned query, including text outside the Context fields.

Each JSONL row has a question and expected paths relative to `knowledge/`,
for example `{"query":"How do I resume a session?","expected":["concepts/resume.md"]}`.
Pin the Git revision when comparing runs. The historical benchmark examines
up to 30 manifest commits, skips empty or technical logs and logs over 20,000
characters, and keeps the latest eligible version of a day. It checks the
daily manifest hash, searches articles from the parent commit and treats
existing pages that gained a reference to that day as targets. Hit rates,
recall and reciprocal rank are averaged per case. The matched article totals
count day–article pairs so they can also be divided by expected articles to
compute micro recall. Compare single
search results separately from the union of topic searches. Historical edits
are a proxy for relevance. These scores do not measure answer accuracy or
whether the compiler preserved every decision.

### Checking retained knowledge

Use a versioned set of cases and a local Git checkout containing the referenced
source revisions. From the compiler directory, run
`uv run --locked --inexact python scripts/benchmark.py --quality "$CASES" --source-repo "$REPO"`.
Use absolute paths for both inputs. Add `--case s39-time` to inspect the time
comparison in the factory's sample set. The command reads existing evidence
without compiling logs or asking a model. Save stdout as JSON to compare runs.
A completed check can report losses and still exit successfully. Inspect each
case for unavailable evidence before interpreting the totals. Human judgments
about meaning apply only to the cited publications.
Literal checks can target a complete dialogue (`within_section` with a unique
`## nxNN` heading) or one table row (`within_row` with a unique Markdown
link). Missing or ambiguous boundaries fail the run. A literal check does
not detect arbitrary paraphrases. Reassess meaning when changing a source.

### Comparing pass counts

Add `--compare-topics` to the historical command to evaluate a candidate
grouping on the same snapshots. The candidate considers adjacent fragments
with a single shared Story identifier and at least one decision reference,
up to 20,000 characters per group. This is an offline diagnostic. It does
not alter the production split. A shared identifier alone cannot establish
that two discussions have the same purpose.

Check the individual days for lost and added target paths. A path available
in the snapshot does not guarantee that its relevant passage reached the
prompt. The context measurement includes the topic and the rendered article
block. Fixed instructions, schema and catalog are excluded. The 60,000
character limit applies only to the article block.

## Technical Reference

See **[AGENTS.md](AGENTS.md)** for the complete technical reference: article formats, hook architecture, script internals, cross-platform details, costs, and customization options. AGENTS.md is designed to give an AI agent everything it needs to understand, modify, or rebuild the system.


## Local checks

Run tests inside the project environment so that the test runner can import PyYAML and exercise the encoder with NumPy. No model files are needed for the unit tests.

```bash
uv run --locked --extra semantic --with pytest python -m pytest -q
uv run --locked ruff check --no-fix .
```
