# Dual-HiFo + Behavior-Diverse Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution). Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Make the Dual-HiFo training flow use the existing behavior-diverse survivor policy for inner heuristics, with explicit configuration and observable diversity diagnostics.

**Architecture:** Port the reviewed Dual-HiFo flow (inner/outer navigators, cross-level evidence, rule/LinUCB global controller) onto the diversity branch. Keep `BehaviorPopulation` as the only subtask survivor policy, merge the run-local evaluator changes with the result-JSON behavior descriptor path, and replace the global-controller inner pass's direct `save_solution` call with measured admission.

**Tech Stack:** Python 3.12+, uv, Hydra/OmegaConf, pytest, existing FakeLLM tests; no new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-30-dual-hifo-diversity-design.md`

## Global Constraints

- Use Python 3.12+ and uv.
- Unit tests never call external LLM APIs; FakeLLM is mandatory for generation.
- Generated code runs only in timeout-limited subprocesses.
- Test results never participate in selection.
- Keep `BehaviorPopulation` policy version `behavior-maxmin-log1p-v1` and default `diversity_fraction = 0.3`.
- Outer optimizer population stays score-based.
- Do not commit unrelated user files (`report/`, `*.pdf`, `*.pptx`, `*.xlsx`, `MoH/cfg/llm_client/local.yaml`, `.DS_Store`).

## Review Focus

1. A run-local heuristic file must contain exactly the evaluated bytes, or the evaluator's `code_sha256` will not match `code_digest` and every candidate is rejected.
2. The global-controller inner pass must not call `save_solution`; `BehaviorPopulation` raises for unmeasured insertion, and a swallowed exception would silently make every inner pass empty.
3. A failing candidate must not erase existing survivors or crash a Dual-HiFo mode.
4. `full_moh` mode must keep parity with plain `MoH` while still using the behavior population.
5. Event diagnostics must be JSON-serializable and must not change existing event fields.

---

### Task 1: Add red tests for diversity inside Dual-HiFo

**Files:**
- Create: `MoH/tests/test_dual_hifo_diversity.py`
- Test: `MoH/tests/test_dual_hifo_diversity.py`

**Interfaces:**
- Consumes: `dual_hifo.DualHiFoMoH`, `utils.behavior_population.BehaviorPopulation`, `utils.run_logger.RunLogger`.
- Produces: fixture that builds a real `DualHiFoMoH` with a temp dataset and mocked `_run_code` result files.

- [x] **Step 1: Write the failing tests**

Use the result-JSON pattern from `MoH/tests/test_behavior_training.py`. Cover:
- complementary survivor survives in `dual_hifo_independent` and `dual_hifo_cross_level`;
- `diversity_fraction=0` drops it;
- `_run_inner_pass` admits the measured heuristic instead of calling `save_solution`;
- inner events include `behavior_diversity` and `population_policy`;
- invalid/partial result is rejected without crashing.

- [x] **Step 2: Run red**

`UV_CACHE_DIR=.uv-cache uv run pytest -q MoH/tests/test_dual_hifo_diversity.py`

Expected: FAIL because `dual_hifo` does not exist on this branch.

### Task 2: Port the Dual-HiFo flow code

**Files:**
- Create: `MoH/dual_hifo.py`, `MoH/utils/dual_hifo.py`, `MoH/utils/global_controller.py`, `MoH/cfg/dualhifo.yaml`, `MoH/DUAL_HIFO.md`
- Modify: `MoH/main.py`, `MoH/utils/llm_client/base.py`, `MoH/utils/llm_client/openai.py`, `MoH/utils/utils.py`
- Copy from `origin/cross-level-adaptive-foresight`; keep user-local config untouched.

- [x] **Step 1: Copy reviewed flow modules and tests**

`git show origin/cross-level-adaptive-foresight:<path> > <path>` for the files above, plus `MoH/tests/test_dual_hifo.py`, `test_dual_hifo_integration.py`, `test_global_controller.py`, `test_global_controller_integration.py`, `test_moh_budget_isolation.py`, `test_provider_budget.py`, and append the extra `test_code_extraction.py` cases.

- [x] **Step 2: Wire `main.py`**

Use the branch's conditional `DualHiFoMoH` dispatch and provider budget. Do not change unrelated CLI behavior.

### Task 3: Merge `moh.py` and config with behavior-aware evaluation

**Files:**
- Modify: `MoH/moh.py`, `MoH/cfg/config.yaml`

**Interfaces:**
- `_run_code(..., *, result_path)` writes a run-local `logs/heuristic_iter*_<task>_<mode>.py` with exactly `algorithm_str`, and passes `--heuristic-path` plus `--result-path`.
- `evaluate_heuristic` keeps budget pre-check, behavior validation, registry, admission.
- `read_base_algorithm` combines `_solution_path` isolation with legacy reevaluation.
- `run_meta_optimizer` keeps `stop_reason` and provider-budget early stop.

- [x] **Step 1: Resolve the two conflict files by hand**
- [x] **Step 2: Run focused tests**

`UV_CACHE_DIR=.uv-cache uv run pytest -q MoH/tests/test_behavior_training.py MoH/tests/test_dual_hifo_diversity.py`

### Task 4: Replace the inner-pass bypass and record diversity diagnostics

**Files:**
- Modify: `MoH/utils/dual_hifo.py`

- [x] **Step 1: In `_run_inner_pass`, remove `subtask_pop.save_solution`**

Call `_ensure_measured_candidate(task, code, idea)` when available and report the measured mean gap. A returned code must already be admitted by `get_improver`; the explicit call makes the inner pass self-contained and idempotent.

- [x] **Step 2: Add diagnostics to `evaluate_heuristic` events**

Record `behavior_diversity = subtask_pop.diagnostics(problem_type)` and `population_policy = subtask_pop.policy_metadata()` when available.

- [x] **Step 3: Add explicit `population.diversity_fraction: 0.3` to `cfg/dualhifo.yaml`**

### Task 5: Adapt ported tests to measured behavior

**Files:**
- Modify: `MoH/tests/test_moh_budget_isolation.py`, `MoH/tests/test_global_controller_integration.py`
- Modify: `MoH/tests/test_deploy_cli.py` only if a ported assertion needs it.

- [x] **Step 1: Replace `save_solution` fakes with descriptor admission**

Use `BehaviorDescriptor(self.subtask_pop.identities[task], gaps, mean)` and keep `_behavior_registry` coherent where `_ensure_measured_candidate` is exercised.

- [x] **Step 2: Update the run-local `_run_code` test signature to include `result_path`**

### Task 6: Full verification and commit

- [x] **Step 1: Run focused suites**

`UV_CACHE_DIR=.uv-cache uv run pytest -q MoH/tests/test_dual_hifo_diversity.py MoH/tests/test_dual_hifo.py MoH/tests/test_dual_hifo_integration.py MoH/tests/test_global_controller.py MoH/tests/test_global_controller_integration.py MoH/tests/test_moh_budget_isolation.py MoH/tests/test_provider_budget.py MoH/tests/test_behavior_training.py`

- [x] **Step 2: Run full checks**

`UV_CACHE_DIR=.uv-cache uv run pytest -q`
`UV_CACHE_DIR=.uv-cache uv run ruff check .`

- [x] **Step 3: Commit only the feature files**

`git add` the new/modified code, config, docs, and tests; leave unrelated user files uncommitted.

- [x] **Step 4: Report changed files, verification, and any remaining ruff findings.**

## Implementation result (2026-11-30)

All tasks completed. Full verification: 228 passed, 10 subtests; Ruff reports
the same 35 pre-existing findings as the pre-change baseline (no new findings).
