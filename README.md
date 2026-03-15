# ARCHIVE - NOT THE WORKING CODEBASE

This repository is an archived spike/prototype.
It contains useful design notes and partial implementations,
but it is not the active or recommended OpenClawBrain codebase.

# OpenClawBrain

A learning context engine for [OpenClaw](https://github.com/openclaw/openclaw). Fork of [lossless-claw](https://github.com/Martian-Engineering/lossless-claw) that adds a paper-faithful reinforcement learning layer for context routing.

**Your OpenClaw agent should not relearn the same lesson twice.**

**Project site:** [openclawbrain.ai](https://openclawbrain.ai)

**Featured paper:** [Jonathan Gu's 2016 reinforcement-learning paper](https://openclawbrain.ai/jonathan-gu-2016-reinforcement-learning-paper.pdf) — the paper behind the corrected policy-gradient story informing the project's learning direction.

OpenClawBrain combines two systems in one plugin:

- **Lossless transcript memory** (inherited from lossless-claw) — every message persisted, older chunks summarized into a DAG, nothing lost
- **Learned retrieval brain** — a knowledge graph whose routing policy learns from outcomes, so the agent gets better at surfacing the right context over time

The brain learns what context matters. It remembers corrections, discovers which tool patterns work, and stops repeating mistakes — all from real usage signals.

## Table of contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Brain tools](#brain-tools)
- [Configuration](#configuration)
- [The learning algorithm](#the-learning-algorithm)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Development](#development)
- [License](#license)

## How it works

On every turn, OpenClawBrain does two things:

1. **Lossless context management** — persists messages, summarizes old chunks, assembles context under budget (inherited from lossless-claw, unchanged)
2. **Learned retrieval** — traverses a knowledge graph to find the best context for this specific query, using a routing policy that improves from outcomes

The brain assembles context in four sections, by priority:

1. **Correction cards** — human-taught fixes ("use X not Y")
2. **Route-selected evidence** — nodes the learned policy selected for this query
3. **Toolcards and playbooks** — when/how to use specific tools, successful workflow patterns
4. **Transcript support** — fresh conversation tail + archival recall from the summary DAG

After each interaction, the brain harvests reward signals from four sources:

| Source | Trust | Examples |
|--------|-------|----------|
| **Human** | Highest | "No, that's wrong", "Perfect!", `brain_teach` corrections |
| **Self** | High | Tool success/failure, test pass/fail, deploy success |
| **Scanner** | Medium | Repeated patterns, workflow structure, co-firing nodes |
| **Teacher** | Low | Off-path LLM evaluation of routing decisions |

These signals update the routing policy via the paper's full-trajectory REINFORCE algorithm, so the brain learns which context paths lead to good outcomes.

## Quick start

### Prerequisites

- OpenClaw with plugin context engine support
- Node.js 22+
- An LLM provider configured in OpenClaw (used for summarization and teacher evaluation)

### Install

```bash
openclaw plugins install @jonathangu/openclawbrain
```

Or link a local checkout for development:

```bash
openclaw plugins install --link /path/to/openclawbrain
```

The install command records the plugin, enables it, and sets it as the active `contextEngine`.

### Initialize the brain

The brain initializes automatically on first load. It discovers workspace sources (markdown, code, configs, OpenClaw memory files), chunks them structure-aware, computes embeddings, and builds a seed graph with sibling and semantic edges.

You'll see:

```
[brain] Brain initialized: 142 nodes (87 chunks, 23 workflows, 12 toolcards, 20 bridges), 489 edges
```

### Teach it something

```
Use brain_teach to teach the brain: "For deployment errors, always check the CI logs first"
```

The brain creates a high-trust correction node that will be surfaced whenever a similar query comes up.

## Brain tools

Three new agent tools, alongside the inherited LCM tools (`lcm_grep`, `lcm_describe`, `lcm_expand`, `lcm_expand_query`):

### `brain_teach`

Teach the brain a correction, pattern, or preference. Creates a high-trust human node.

```
brain_teach instruction="use gh pr create, not hub" kind="correction" tags=["git", "pr"]
```

### `brain_status`

Show brain health: node/edge counts by kind, pack version, learning stats, pending labels, recent traces.

```
brain_status
```

### `brain_trace`

Show the detailed decision trace for the most recent (or specified) brain query. Shows seed ranking, traversal steps with candidate probabilities, fired nodes, vetoed nodes, and the routing footer.

```
brain_trace
brain_trace traceId="bt_abc123"
```

Every brain context injection includes a footer:

```
Brain v3 · 4 seeds · 3 hops · 5 fired · 1 veto · 2048 chars · trace bt_abc123
```

## Configuration

OpenClawBrain inherits all of lossless-claw's configuration and adds brain-specific settings.

### Brain environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BRAIN_ENABLED` | `true` | Enable/disable the brain learning layer |
| `BRAIN_MAX_HOPS` | `8` | Maximum traversal depth per query |
| `BRAIN_LEARNING_RATE` | `0.01` | REINFORCE learning rate |
| `BRAIN_DECAY_RATE` | `0.995` | Weight decay rate toward structural priors |
| `BRAIN_TRAINER_INTERVAL_MS` | `30000` | Background trainer tick interval (ms) |
| `BRAIN_TEACHER_ENABLED` | `true` | Enable off-path teacher evaluation |
| `BRAIN_MUTATIONS_ENABLED` | `true` | Enable structural graph mutations |
| `BRAIN_SERVING_TEMPERATURE` | `0.1` | Softmax temperature for serving (low = exploit) |
| `BRAIN_LEARNING_TEMPERATURE` | `1.0` | Softmax temperature for learning (high = explore) |
| `BRAIN_BUDGET_FRACTION` | `0.3` | Fraction of context window reserved for brain content |
| `BRAIN_SEMANTIC_THRESHOLD` | `0.7` | Cosine similarity threshold for semantic edges |

### Inherited LCM configuration

All lossless-claw settings continue to work. See the [LCM configuration section](#inherited-lcm-configuration-reference) below.

### Recommended starting configuration

```bash
# Brain
BRAIN_ENABLED=true
BRAIN_TEACHER_ENABLED=true

# LCM (inherited)
LCM_FRESH_TAIL_COUNT=32
LCM_INCREMENTAL_MAX_DEPTH=-1
LCM_CONTEXT_THRESHOLD=0.75
```

## The learning algorithm

OpenClawBrain implements the corrected REINFORCE update rule from [Gu (2016)](https://github.com/jonathangu/openclawbrain/blob/main/SPEC.md):

```
∂/∂ρ v_ρ(s_t) = E[z · Σ_{l=t}^{T} ∂logP_ρ(a_l|s_l)/∂ρ]
```

Key properties:

- **Full-trajectory credit assignment** — every routing decision in the episode gets credit for the outcome, not just the last step. This is the paper's correction over Williams (1992).
- **Stochastic policy** — the router samples from a softmax distribution over edges + STOP. Never argmax, even at low temperature.
- **Terminal reward only** — reward is assigned at the end of the episode (when the traversal terminates), not at intermediate steps.
- **Finite game** — traversal is bounded by `maxHops`, budget, and the explicit STOP action.
- **Baseline variance reduction** — exponential moving average of recent rewards reduces gradient variance.

### Structural mutations

The brain proposes structural changes to the knowledge graph:

| Mutation | When | What happens |
|----------|------|-------------|
| **Split** | A node has mixed content, only part fires | Split into focused sub-nodes |
| **Merge** | Near-duplicate nodes always co-fire | Merge into one, redirect edges |
| **Connect** | Successful episodes bridge two regions | Add learned edge between them |
| **Prune** | Edge weight decayed near zero, no recent traversal | Remove dormant edge |
| **Inject** | Human correction or novel successful pattern | Create new dedicated node |

All mutations go through a **replay gate** before promotion: replay recent episodes against the mutated graph to verify no regression.

### Pack promotion

The brain uses immutable serving packs. The gateway reads only the promoted pack. The learner daemon writes to mutable state and candidate packs. Promotion requires passing health gates:

- `firedPerQuery ≥ 1.0`
- `dormantPercent < 30%`
- `orphanCount < 10`
- No human-positive episodes regressed

See [PROMOTION_POLICY.md](PROMOTION_POLICY.md) for the full evidence ladder.

## Architecture

```
OpenClawBrain
├── Runtime plugin (OpenClaw contextEngine slot owner)
├── Transcript substrate (inherited LCM: messages, summaries, DAG, tools)
├── Learner daemon (teacher/scanner/outcome/mutation/promotion)
└── Immutable serving packs
```

**Sacred rule:** LCM's summary DAG is not the brain's learned graph. They are complementary systems connected by bridge nodes.

- **LCM** answers: "what happened in prior sessions and long chats?"
- **Brain** answers: "what reusable context and workflows matter for this specific query?"

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full diagram and data flow.

## Documentation

- [SPEC.md](SPEC.md) — MDP formalization, update rule, policy definition
- [ARCHITECTURE.md](ARCHITECTURE.md) — Two-layer architecture, data flow, serving isolation
- [PROMOTION_POLICY.md](PROMOTION_POLICY.md) — Replay gates, health thresholds, evidence ladder
- [PLAN.md](PLAN.md) — Implementation plan and status

### Inherited LCM documentation

- [Configuration guide](docs/configuration.md)
- [Architecture (LCM)](docs/architecture.md)
- [Agent tools (LCM)](docs/agent-tools.md)
- [TUI Reference](docs/tui.md)
- [FTS5 setup](docs/fts5.md)

## Development

```bash
# Install dependencies
npm install

# Run all tests (302 tests: 247 LCM + 55 brain)
npm test

# Run brain tests only
npx vitest run --dir test/brain

# Type check
npx tsc --noEmit

# Run a specific test file
npx vitest test/brain/update.test.ts
```

### Project structure

```
index.ts                        # Plugin entry point (LCM + brain registration)
src/
  brain/                        # Learned retrieval brain (new)
    types.ts                    # All interfaces and type definitions
    graph.ts                    # In-memory knowledge graph (adjacency lists, cosine seeds)
    policy.ts                   # Softmax routing policy (stochastic, never argmax)
    traverse.ts                 # Full MDP traversal (seed → expand → sample → fire → STOP)
    update.ts                   # REINFORCE with full-trajectory credit (Lemma 6.1)
    decay.ts                    # Weight decay toward structural priors
    health.ts                   # Graph health metrics for promotion gates
    store.ts                    # SQLite CRUD for brain_* tables
    migration.ts                # Brain table schema (8 tables)
    ingest.ts                   # Source discovery, chunking, seed graph building
    episode.ts                  # Episode recording and replay
    trace.ts                    # Decision trace recording and footer generation
    harvester.ts                # Label harvesting (human/self/scanner patterns)
    teacher.ts                  # Off-path async LLM teacher
    trainer.ts                  # Background learning loop
    mutator.ts                  # Structural mutations (split/merge/prune/connect/inject)
    pack.ts                     # Immutable pack management and replay gates
    tools.ts                    # brain_teach, brain_status, brain_trace tools
    service.ts                  # BrainService orchestrator
    index.ts                    # Public API re-exports
  engine.ts                     # LcmContextEngine (inherited)
  assembler.ts                  # Context assembly (inherited)
  compaction.ts                 # DAG compaction (inherited)
  summarize.ts                  # LLM summarization (inherited)
  retrieval.ts                  # Grep/describe/expand (inherited)
  expansion.ts                  # DAG expansion (inherited)
  expansion-auth.ts             # Delegation grants (inherited)
  expansion-policy.ts           # Expansion routing (inherited)
  large-files.ts                # Large file handling (inherited)
  integrity.ts                  # DAG integrity checks (inherited)
  types.ts                      # LCM dependency injection types (inherited)
  db/                           # Database layer (inherited + brain migrations)
  store/                        # LCM stores (inherited)
  tools/                        # LCM tools (inherited)
test/
  brain/                        # Brain tests (55 tests)
  *.test.ts                     # LCM tests (247 tests)
tui/                            # Terminal UI (inherited, Go)
```

### Upstream tracking

This is a fork of [Martian-Engineering/lossless-claw](https://github.com/Martian-Engineering/lossless-claw). See [UPSTREAM_DIFF.md](UPSTREAM_DIFF.md) for the list of modified files and merge strategy.

## Inherited LCM configuration reference

All lossless-claw environment variables continue to work:

| Variable | Default | Description |
|----------|---------|-------------|
| `LCM_ENABLED` | `true` | Enable/disable the LCM transcript layer |
| `LCM_DATABASE_PATH` | `~/.openclaw/lcm.db` | Path to the SQLite database |
| `LCM_CONTEXT_THRESHOLD` | `0.75` | Fraction of context window that triggers compaction |
| `LCM_FRESH_TAIL_COUNT` | `32` | Number of recent messages protected from compaction |
| `LCM_LEAF_MIN_FANOUT` | `8` | Minimum raw messages per leaf summary |
| `LCM_CONDENSED_MIN_FANOUT` | `4` | Minimum summaries per condensed node |
| `LCM_INCREMENTAL_MAX_DEPTH` | `0` | Condensation depth (0 = leaf only, -1 = unlimited) |
| `LCM_SUMMARY_MODEL` | *(from OpenClaw)* | Model override for summarization |
| `LCM_SUMMARY_PROVIDER` | *(from OpenClaw)* | Provider override for summarization |
| `LCM_AUTOCOMPACT_DISABLED` | `false` | Disable automatic compaction after turns |

## License

MIT
