# Spec 002: Weekly dependency audit

## Problem
No workflow audited the pinned dependencies. pip-audit found torch 2.9.1 with fixed advisories
(PYSEC-2025-194, PYSEC-2025-195, PYSEC-2026-1856, PYSEC-2026-2286).

## Requirements
- R1 `security-audit.yml`: pip-audit over every requirements*.txt on dependency changes and
  every Monday; fail only when a fixed version exists.
- R2 torch 2.15.0 (CPU wheels) in requirements.txt and the test workflow.
- R3 The benchmark is rerun on the new version; the training results stay those of run
  44395273109, whose torch version is recorded in results/metrics.json.

## Acceptance
- Audit green; 43 tests pass; benchmark workflow commits results on torch 2.15.0.
