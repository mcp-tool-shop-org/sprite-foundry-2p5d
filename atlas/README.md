# sprite-foundry-2p5d: how it works

Mapped at 2026-12-05 from commit 179528d by Atlas 1.28.0.

## What this is

2 parts, mostly Python (4 files). Work enters through 1 door, and none of them runs a file this map can see.

## What changed since the last map

This is the first map.

## What comes in

1. **Atlas.** On a pull request to main except when only **/*.md changes; on a push to main except when only **/*.md changes; or by hand. Runs no file this map can see.

## What breaks what

No part is imported by another part, and no part sits on the path of two doors.

## What tends to change together

No two source files changed together often enough to name.

Window: 180 days; a pair counts from 3 shared commits, since the window holds fewer than 30 qualifying commits.

## What no test touches

No test files were found by name.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/; 1 write with a path built at run time may land here.

## Where to start

No door runs a file this map can see, so there is no path through this repository to follow.

## What this map cannot see

- 1 write and 1 read use paths built at run time and are not named here.
- 10 writes and 1 read go to a path their caller passes, not to this repository.
- Statistics confidence is low: fewer than 30 qualifying commits in the window, and fewer than 20 source files reach 10 revisions.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
