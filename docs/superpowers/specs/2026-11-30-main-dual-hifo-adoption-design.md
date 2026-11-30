# Adopt main-branch Dual-HiFo exactly

Status: accepted by the user on 2026-11-30 through the direct goal choice
"Thay bằng đúng bản main".

## Requested outcome

The active diversity branch must use the Dual-HiFo implementation that exists on
`main` (commit `8809d0b`), not the experimental extension copied earlier from
`cross-level-adaptive-foresight`. The five official modes remain available, and
the behavior-diverse survivor policy added by the previous task remains active
for inner heuristics.

## Scope

In scope:

- Replace `MoH/dual_hifo.py`, `MoH/utils/dual_hifo.py`, and
  `MoH/cfg/dualhifo.yaml` with `main`'s versions.
- Remove the Cross-Level Global Controller extension:
  - `MoH/utils/global_controller.py`,
  - `MoH/tests/test_global_controller.py`,
  - `MoH/tests/test_global_controller_integration.py`,
  - global-controller config entries, modes, docs, and tests.
- Keep `main`'s five modes only: `full_moh`, `inner_hifo`, `outer_hifo`,
  `dual_hifo_independent`, `dual_hifo_cross_level`.
- Keep the branch's behavior-diverse population integration:
  `BehaviorPopulation` remains the only survivor policy for subtask heuristics,
  and inner `evaluated` events keep `behavior_diversity`/`population_policy`
  diagnostics.
- Keep the main-branch runtime safeguards already merged into `moh.py`
  (run-local heuristic file, result JSON, eval budget, seed bound, solution
  isolation, provider budget) and the branch's behavior-aware admission.

Out of scope:

- The rule/LinUCB global controller and its decision/progress telemetry.
- Changes to the five-mode prompt guidance, dual-hifo controller equations, or
  outer score-based population.
- Real LLM or TSP experiments.

## Acceptance criteria

- `HiFoConfig` rejects `dual_hifo_global_rule` / `dual_hifo_global_bandit`
  (the modes do not exist on `main`).
- `cfg/dualhifo.yaml` contains no `global_controller` block and still exposes
  `population.diversity_fraction` (0.3) either directly or through
  `cfg/config.yaml`.
- `DualHiFoMoH` constructs successfully for all five modes, and every mode
  admits through `BehaviorPopulation`.
- Complementary candidates survive in all five modes; `diversity_fraction=0`
  remains quality-only.
- The removed global-controller files/tests no longer exist.
- Full test suite passes and Ruff reports no new findings beyond the recorded
  baseline.

## Verification

```sh
UV_CACHE_DIR=.uv-cache uv run pytest -q
UV_CACHE_DIR=.uv-cache uv run ruff check .
```

Baseline before this change: 228 passed, 10 subtests; Ruff 35 pre-existing
findings.
