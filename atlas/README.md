# sprite-foundry-2p5d: how it works

Mapped at 2026-12-07 from commit 9ed9e05 by Atlas 1.28.0.

## What this is

5 parts, mostly Python (11 files). Work enters through 4 doors; the busiest is CI, which reaches 3 parts.

## What changed since 2026-12-05 (179528d)

- fuzz now imports the repository root.
- tests now imports fuzz.
- tests now imports the repository root.
- CI (.github/workflows/ci.yml) is a new door. It starts on a pull request to main except when only **/*.md changes; on a push to main except when only **/*.md changes; or by hand. It runs tests/.
- Fuzz (.github/workflows/fuzz.yml) is a new door. It starts by hand. It runs no file this map can see.
- OpenSSF Scorecard (.github/workflows/scorecard.yml) is a new door. It starts on a `branch_protection_rule` event; on a schedule (`53 6 * * 0`), Sunday at 06:53 UTC; or by hand. It runs no file this map can see.
- .github/workflows/ is now read by tests/test_fuzz_harnesses.py.
- .github/workflows/*.yml is now read by tests/test_fuzz_harnesses.py.
- .github/workflows/fuzz.yml is now read by tests/test_fuzz_harnesses.py.
- And 6 more new writers and readers of places.
- fuzz is a new part, drawn from `fuzz/**`.
- requirements is a new part, drawn from `requirements/**`.
- tests is a new part, drawn from `tests/**`.
- 48 files added and 3 changed content, across 5 parts.

## What comes in

1. **CI.** On a pull request to main except when only **/*.md changes; on a push to main except when only **/*.md changes; or by hand. Runs tests/.
2. **Atlas.** On a pull request to main except when only **/*.md changes; on a push to main except when only **/*.md changes; or by hand. Runs no file this map can see.
3. **Fuzz.** By hand. Runs no file this map can see.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`53 6 * * 0`), Sunday at 06:53 UTC; or by hand. Runs no file this map can see.

## What happens through CI

1. The workflow runs tests/ in tests.
2. That reaches fuzz (5 files) and the repository root (4 files).

## Who reads the results

CI writes nothing this map can see.

## The other doors

**Atlas** runs no file this map can see.

**Fuzz** runs no file this map can see.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

## What breaks what

- **the repository root** is imported by 1 part (fuzz), and by 1 more only from tests; it sits on the path of 1 door.
- **fuzz** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.

## What tends to change together

No two source files changed together often enough to name.

Window: 180 days; a pair counts from 3 shared commits, since the window holds fewer than 30 qualifying commits.

## What no test touches

Every code part is imported by at least one test.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/ and requirements/; 1 write with a path built at run time may land here.

## Where to start

.github/workflows/ci.yml → fuzz/fuzz_common.py

Read those in order to follow one pull request end to end.

## What this map cannot see

- 1 write and 1 read use paths built at run time and are not named here.
- 10 writes and 1 read go to a path their caller passes, not to this repository.
- 5 writes go to a temporary directory, not to this repository.
- Statistics confidence is low: fewer than 30 qualifying commits in the window, and fewer than 25 source files reach 10 revisions.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
