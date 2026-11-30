# Behavior-diverse selection in the Dual-HiFo run flow

Status: accepted for implementation on 2026-11-30 from the user's direct goal
request and the Dual-HiFo report's stated future direction. This spec extends
`2026-10-30-behavior-diverse-population-design.md`; it does not replace it.

> **Update 2026-11-30:** The global-controller portions of this spec are
> superseded by `2026-11-30-main-dual-hifo-adoption-design.md`. The branch now
> uses exactly the five-mode Dual-HiFo from `main`; the behavior-diverse policy
> requirements here remain in force.

## Requested outcome

On the active diversity branch (`MoH-diversy`; the request calls it
`MoH-diversity`), the Dual-HiFo training flow must use the existing
quality-plus-behavior diversity survivor policy for its inner (subtask)
heuristic populations. A Dual-HiFo run must no longer select inner heuristics by
score alone, and a diversity selection must be observable in the run artifacts.

The report currently says Diverse-Pop is evaluated only as a standalone
configuration and lists integrating it into Dual-HiFo as future work. This
change implements that integration.

## Scope

In scope:

- Bring the reviewed Dual-HiFo training flow from
  `origin/cross-level-adaptive-foresight` onto this branch: the `DualHiFoMoH`
  entrypoint, inner/outer navigators, cross-level prompt evidence, the
  rule/LinUCB global controller, its config, and its offline tests.
- Keep `utils.behavior_population.BehaviorPopulation` as the single survivor
  policy for subtask heuristics in every mode, including the global-controller
  inner pass.
- Preserve existing MoH diversity behavior: validated per-instance descriptors,
  quality elites, greedy max-min diversity slots, snapshot round-trip, and
  legacy reevaluation.
- Expose `population.diversity_fraction` explicitly in `cfg/dualhifo.yaml`
  (default 0.3, matching the report's K=10, f=0.3 setup).
- Add behavior-diversity diagnostics to Dual-HiFo inner events so a run records
  survivor size, best mean gap, and mean pairwise behavior distance.
- Adapt the ported Dual-HiFo tests to the behavior population instead of the
  removed `Pop.save_solution` admission path.

Out of scope:

- A new selection algorithm, new distance metric, or new behavior descriptor.
- Diversity selection for the outer optimizer population. The approved
  behavior-population spec keeps the outer population score-based; Dual-HiFo
  guidance for that population is unchanged.
- Test-set evaluation for selection.
- Real LLM experiments or claims of improved solution quality.

## Required integration behavior

1. `DualHiFoMoH(cfg, ...)` constructs the same behavior-aware `MoH` base, so
   `subtask_pop` is a `BehaviorPopulation` for every mode.
2. `MoH.evaluate_heuristic` keeps the single parent-owned admission path:
   run the evaluator with a run-local heuristic file and a result JSON file,
   validate the descriptor, register it, and admit it to `BehaviorPopulation`.
   The run-local file must contain exactly the evaluated source bytes so the
   evaluator's `code_sha256` matches `utils.behavior.code_digest`.
3. `DualHiFoMoHMixin.evaluate_heuristic` still observes every validation result
   in the inner navigator and logs the event. It must not bypass or replace
   `MoH.evaluate_heuristic`.
4. The global-controller inner pass (`_run_inner_pass`) must not call
   `subtask_pop.save_solution`, because `BehaviorPopulation` rejects unmeasured
   insertion. It must use the measured admission path (`get_improver` already
   admits; the pass may explicitly call `_ensure_measured_candidate` for
   idempotent confirmation) and keep the measured mean gap as the reported
   utility.
5. A failed candidate in any mode remains a logged failure and does not crash
   the run or erase existing survivors.
6. `dual_hifo_events.jsonl` inner `evaluated` events gain
   `behavior_diversity` (`size`, `best_mean_gap`, `mean_pairwise_distance`) and
   `population_policy` (`version`, `diversity_fraction`) when the population
   supports them. Existing event fields keep their meaning.
7. `full_moh` mode keeps parity with plain `MoH` (no Dual-HiFo prompt changes,
   no event file), while still using the behavior population.

## Acceptance criteria

- In `dual_hifo_independent` and `dual_hifo_cross_level`, evaluating a
  lower-quality candidate whose per-instance gap vector is complementary to the
  best candidate keeps it in the population; a redundant candidate does not
  consume the diversity slot.
- With `population.diversity_fraction: 0` in a Dual-HiFo run, selection is
  quality-only and the complementary candidate is dropped.
- A global-controller mode (`dual_hifo_global_rule`) completes an inner pass
  without raising `save_solution` rejection and admits the measured heuristic.
- Existing behavior, Dual-HiFo controller, global-controller, deployment and
  inference tests pass.
- `uv run ruff check .` reports no new findings beyond the recorded baseline,
  and `uv run pytest -q` passes.

## Verification commands

```sh
UV_CACHE_DIR=.uv-cache uv run pytest -q
UV_CACHE_DIR=.uv-cache uv run ruff check .
```

Baseline before this change: 170 passed, 10 subtests; Ruff reported 35
pre-existing findings. Report any remaining findings rather than hiding them.
