# Upstream Tracking

**Upstream:** https://github.com/Martian-Engineering/lossless-claw
**Base commit:** 4fdb53c (tagged as `upstream/v0.3.0`)
**Fork:** https://github.com/jonathangu/openclawbrain

## Files Modified from Upstream

- `src/db/migration.ts` — Added `runBrainMigrations(db)` call
- `src/assembler.ts` — Brain context injection in `assemble()`
- `src/engine.ts` — Label harvesting in `ingestSingle()`
- `src/expansion-policy.ts` — Optional brain router parameter
- `index.ts` — Brain tool and service registration
- `package.json` — Added `@xenova/transformers` dependency, updated metadata
- `openclaw.plugin.json` — Added brain config properties

## Files Added

- `src/brain/*.ts` — Complete brain learning layer (20 files)
- `test/brain/*.test.ts` — Brain tests (13 files)
- `SPEC.md`, `ARCHITECTURE.md`, `PROMOTION_POLICY.md` — Spec documents
- `PLAN.md` — Implementation plan

## Merge Strategy

Rebase onto upstream tags. Keep this file updated on each merge.
