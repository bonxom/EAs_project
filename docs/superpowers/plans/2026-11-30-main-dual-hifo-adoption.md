# Main-branch Dual-HiFo Adoption Implementation Plan

> **For agentic workers:** Native execution in this session. Steps use checkbox (`- [x]`) syntax.

**Goal:** Replace the experimental Dual-HiFo + global-controller files on the new `DualHiFo-diversiry` branch with exactly `main`'s five-mode Dual-HiFo, while keeping behavior-diverse selection.

**Architecture:** Restore `main`'s `dual_hifo.py`, `utils/dual_hifo.py`, `cfg/dualhifo.yaml`, and its two dual-hifo tests. Re-apply only the behavior-diversity diagnostics to the main mixin. Delete the global controller module, tests, config, and docs.

**Tech Stack:** Python 3.12+, uv, pytest, FakeLLM; no new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-30-main-dual-hifo-adoption-design.md`

## Global Constraints

- `main`'s five modes only; the global controller is removed.
- `BehaviorPopulation` remains the only subtask survivor policy.
- No external LLM calls in tests.
- Keep user files (`MoH/cfg/llm_client/local.yaml`, report artifacts) uncommitted.
- Baseline: 228 passed, 10 subtests; Ruff 35 pre-existing findings.

## Review Focus

1. `main`'s `evaluate_heuristic` must still record `behavior_diversity` and `population_policy`.
2. `HiFoConfig` must reject the removed global modes.
3. The main dual-hifo integration test's event-level assertion depends on no `progress` events; removing the global mixin restores that.
4. `moh.py` stays behavior-aware; do not restore main's `_run_code` or evaluator path.
5. Removed files must not be imported anywhere.

---

### Task 1: Red tests for main-only surface

- [x] Add to `MoH/tests/test_dual_hifo_diversity.py`:
  - all five modes keep a complementary survivor;
  - `HiFoConfig(mode="dual_hifo_global_rule")` raises `ValueError`;
  - `cfg/dualhifo.yaml` has no `global_controller` and has `population.diversity_fraction == 0.3`;
  - remove the global inner-pass test.
- [x] Run `UV_CACHE_DIR=.uv-cache uv run pytest -q MoH/tests/test_dual_hifo_diversity.py` and confirm the new assertions fail.

### Task 2: Restore main files and remove the extension

- [x] `git checkout main -- MoH/dual_hifo.py MoH/utils/dual_hifo.py MoH/cfg/dualhifo.yaml MoH/tests/test_dual_hifo.py MoH/tests/test_dual_hifo_integration.py`
- [x] Add `population.diversity_fraction: 0.3` to `cfg/dualhifo.yaml`.
- [x] Add behavior diagnostics to the main `evaluate_heuristic` event.
- [x] Delete `MoH/utils/global_controller.py`, `MoH/tests/test_global_controller.py`, `MoH/tests/test_global_controller_integration.py`.

### Task 3: Update docs and references

- [x] Rewrite `MoH/DUAL_HIFO.md` for the five modes + diversity only.
- [x] Remove global-controller modes from `MoH/README.md`.
- [x] Add this adoption note to the spec history.

### Task 4: Verify

- [x] Run focused dual-hifo/behavior tests.
- [x] Run `UV_CACHE_DIR=.uv-cache uv run pytest -q`.
- [x] Run `UV_CACHE_DIR=.uv-cache uv run ruff check .` and compare to the 35-finding baseline.
- [x] Commit on `DualHiFo-diversiry`.

## Implementation result (2026-11-30)

Completed on branch `DualHiFo-diversiry`. The branch now carries `main`'s
five-mode Dual-HiFo plus the behavior-diversity instrumentation and config.
The global controller module, its tests, config block, modes, and docs are
removed. Verification: 216 tests and 10 subtests pass; Ruff remains at the
35-finding pre-change baseline.
