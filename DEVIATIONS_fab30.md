# Deviations from PREREGISTRATION_fab30.md (SHA-256 ddcf4087...; commit 0f455d17)

Recorded 2026-11-04 17:45 CST, after the run finished and BEFORE any analysis command was run
or any outcome field (gate decision, costs, deployed rule) was inspected. Only run-health fields were read.

## D1  Nine trials not run (driver bug, scenario FD1)
- 720 trial records were written; 9 contain {"error": "eval_failed"} and no LLM call (wall time 0.02-0.03 s):
  FD1|SPT|seed0, FD1|CR|seed1, FD1|SPT|seed2, FD1|CR|seed2, FD1|CR|seed5, FD1|CR|seed6, FD1|FIFO|seed7, FD1|SPT|seed7, FD1|CR|seed7.
- Cause (reproduced without the LLM): laosa.py tests the incumbent's fitness after the change with
  "if degraded_fitness", which treats a fitness of exactly 0.0 as a failure. In FD1 (a change that leaves the
  library costs almost unchanged, cf. fab30_sanity.json) the incumbent's cost equals the reference cost exactly for
  these 9 trials; all 15 other FD1 trials have non-zero fitness and ran normally. The bug never triggered in the
  WGS runs (all main30/confirm30 trials ran).
- Handling: (a) primary analysis = the pre-registered commands run unchanged on the 711 completed trials; the 9 trials
  count as missing (not as violations and not as successes). (b) Completion: the check is corrected to
  "is not None" and only these 9 trials are run with the unchanged design; results with all 720 trials are reported
  as a sensitivity analysis next to the primary analysis.
- Usage log: 5,690 lines for 711 trials x 8 calls = 5,688 calls (2 extra lines from retries).

## D2  Endpoint F1 denominator
- F1 was stated as "<= 3 of 720"; with 711 completed trials it is evaluated as "<= 3 of 711" (stricter in rate terms).
