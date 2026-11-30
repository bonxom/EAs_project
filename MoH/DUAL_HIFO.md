# Dual-HiFo on MoH

This branch combines the reviewed Dual-HiFo training flow with the
behavior-diverse heuristic population. The flow builds on the `MoH/` training
implementation, not the separate `src/moh/` prototype, and preserves the
`improve_algorithm(population, utility, language_model, function_format, task)`
contract with child-process execution.

## Integration

`MoH/main.py` dispatches to `DualHiFoMoH` when the config contains a
`dual_hifo` block:

```python
from moh import MoH
if cfg.get("dual_hifo") is not None:
    from dual_hifo import DualHiFoMoH
    optimizer = DualHiFoMoH(cfg, ROOT_DIR, heu_llm=heu_llm, meta_llm=meta_llm)
else:
    optimizer = MoH(cfg, ROOT_DIR, heu_llm=heu_llm, meta_llm=meta_llm)
```

Run from `MoH/`:

```sh
uv run python main.py --config-name=dualhifo dual_hifo.mode=dual_hifo_independent
```

All modes incur live LLM provider cost.

## Experiment modes

- `full_moh`: original MoH evolution with zero Dual-HiFo prompt modification.
- `inner_hifo`: only candidate heuristic prompts and observations.
- `outer_hifo`: only meta-optimizer prompts and observations.
- `dual_hifo_independent`: both levels, no inner-to-outer history injection.
- `dual_hifo_cross_level`: both levels active with synthesized inner evidence
  (validated AST mechanisms and subtask regimes) injected into outer
  meta-optimizer prompts.
- `dual_hifo_global_rule`: both navigators active; a rule-based cross-level
  global controller chooses between cheap inner passes (`INNER_EXPLORE`,
  `INNER_EXPLOIT`) and outer optimizer evolution (`OUTER_EXPLORE`,
  `OUTER_EXPLOIT`) using C1/C2 diagnosis.
- `dual_hifo_global_bandit`: same action space, controlled by a disjoint LinUCB
  contextual bandit rewarded by cost-normalised elite-quality improvement per
  LLM call. State is persisted to `global_controller_state.json`.

## Behavior-diverse inner populations

The 2026-11-30 integration makes the existing behavior-diverse policy the only
survivor policy for inner (subtask) heuristics in every mode:

- `cfg/dualhifo.yaml` sets `population.diversity_fraction: 0.3`, matching the
  report's `K=10, f=0.3` setup (7 quality elites and up to 3 diversity slots per
  subtask). Override it on the command line for a quality-only ablation:

  ```sh
  uv run python main.py --config-name=dualhifo \
    dual_hifo.mode=dual_hifo_independent population.diversity_fraction=0
  ```

- `MoH.evaluate_heuristic` remains the single parent-owned admission path. It
  writes a run-local heuristic file, passes `--heuristic-path` and
  `--result-path` to `eval.py`, validates the per-instance result against the
  parent-owned `EvaluationIdentity`, registers the descriptor, and admits it to
  `BehaviorPopulation`. The exact evaluated bytes are written so the
  evaluator's `code_sha256` matches `utils.behavior.code_digest`.
- The global-controller inner pass no longer calls
  `subtask_pop.save_solution` (which `BehaviorPopulation` rejects). It relies on
  the measured admission already performed by `get_improver` and confirms it
  idempotently with `_ensure_measured_candidate`, then reports the measured mean
  gap.
- Failed or partial evaluations return the `1e6` sentinel, do not enter the
  population, and do not erase existing survivors.
- `dual_hifo_events.jsonl` inner `evaluated` events include
  `behavior_diversity` (`size`, `best_mean_gap`, `mean_pairwise_distance`) and
  `population_policy` (`version`, `diversity_fraction`), so a Dual-HiFo run
  records the survivor diversity it actually produced.
- `full_moh` mode keeps parity with plain `MoH` (no prompt guidance, no event
  file) while still using the behavior population.

## Runtime safeguards

- `generate_seed_algorithm` is bounded by `seed_max_attempts` (default 15) and
  at most 5 directions per round; it raises `RuntimeError` if no valid seed is
  found.
- `evaluate_heuristic` short-circuits with the `1e6` sentinel when
  `max_eval_calls` is exhausted, without spawning a subprocess.
- `isolate_base_solutions` (true in `dualhifo.yaml`) redirects
  `solution_*.json` read/write to a run-local `base_solutions/` directory.
- `_run_code` writes a run-local heuristic file under `logs/`, passes
  `--heuristic-path`, uses `sys.executable`, and reaps the child after
  `kill()`.
- Provider calls share an optional `provider_budget` across heuristic and meta
  roles; the outer loop stops cleanly when the provider budget is exhausted.

## Offline validation

No test calls an external LLM or runs real TSP evaluation:

```sh
uv run pytest -q tests/test_dual_hifo_diversity.py tests/test_dual_hifo.py \
  tests/test_dual_hifo_integration.py tests/test_global_controller.py \
  tests/test_global_controller_integration.py tests/test_moh_budget_isolation.py \
  tests/test_provider_budget.py
```

## Scientific limitations

- Foresight and credit equations are project-defined v1 policies, not copied
  verbatim from the HiFo paper.
- Dual-HiFo's AST structural duplicate rate is **not** semantic diversity; its
  `semantic_diversity` field is intentionally `null`. Behavior diversity is
  measured separately by the per-instance validation gap descriptor.
- Insight distillation is deterministic AST-based with no auxiliary provider
  calls.
- Inner feedback uses validation results and minimizes gap; the `1e6` failure
  sentinel is never treated as an improvement.
- The global-controller bandit reward is myopic (immediate elite-quality gain
  per LLM call); delayed payoffs are not backpropagated.
- The inherited MoH parent service, optimizer acceptance, and deployment
  semantics still require their own audit.
