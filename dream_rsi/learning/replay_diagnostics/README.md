# Replay diagnostics

Replay ranks a policy using the frontier across a sweep of budget preferences
(`beta`). Exploration runs one default configuration. A policy can improve the
frontier by stopping earlier at some settings while leaving its default
unchanged. How much reward could stopping alone earn? Can it explain the
candidate's score even with perfect foresight?

See [Reproduce the replay diagnostics](../../../scripts/replay_diagnostics/README.md)
for exhaustive checks and a seeded study using the pinned task evaluators.

## Run on a completed evaluation

Point `--results` at a round's `heuristic_history/<round_id>/proposal_results/`
or a result directory from `eval.py --beta-sweep`.

```sh
dream-rsi learning diagnose --results "$RESULTS"
dream-rsi learning diagnose --results "$RESULTS" --fit-worlds 3 --attribute > report.json
```

The command reads `heuristic_eval.json`, `beta_sweep.json`,
`policy_execution_traces.jsonl` and the referenced `raw_scores.json` files.
It prints JSON without importing the candidate, rerunning search or changing
selection. Keep the report outside the learning workspace. It uses future
scores that a live policy must never see. When a workflow index accompanies
an archived round, its evaluator return code must be zero.

Use `--trace-pool PATH` if the pool moved, preserving the original
`<name>/raw_scores.json` files. The report checks recorded probes, endpoints
and rewards. Archives lack content hashes, so edits to unprobed cells or
reuse of a method path can go undetected. Use files from the same evaluation.

- With `--fit-worlds 3`, train **one** stopping schedule on the first three
  scorable traces in the evaluator's order (numbered iterations first,
  `_current` last). Report metrics only on the remaining traces. This split
  applies to the control. The candidate may already have seen those traces.
- Without a split, the control is fitted and scored on the same traces and
  `control_evaluation` is `in_sample`. The evaluator excludes traces with fewer
  than two evaluated cells or a nonpositive best score.
- The comparison uses the whole evaluated grid, even when a candidate's
  planner chose a smaller grid. Failed probes count. Pending cells are
  unavailable. The command requires complete successful sweeps, disjoint
  branch chains with consecutive evaluated prefixes and one fixed worker cap.
  Batches are atomic. Each probe reveals a distinct cell once per run.
  Duplicate cells and per-batch worker overrides are outside this model.

## Read the report

`mean` averages per-trace results with equal weights. `default_probes` and
`default_attainment` come from the policy's separate default summary, even if
its settings are absent from the sweep. Only sweep runs have event logs.
`by_beta` gives mean probes and attainment at each fixed setting. Attainment
is the best observed score (floored at zero) divided by the trace's best.

Compare `candidate_reward` with `exhaustive_reward` (all settings finish the
full grid) and `stopping_reward` (same wave order, different stops).
`stopping_waves` gives one-based cutoffs in sweep order. The final setting
always exhausts, written as `null`, including on deeper test traces. A cutoff
past the end of a shorter trace exhausts it. Cutoffs may repeat. A wave
wider than the worker limit still has a single stopping point.

| Reference | What can change? |
| --- | --- |
| `stopping_reward` | One shared schedule, with an exhaustive last setting |
| `wave_ceiling` | Each trace gets its own optimal stops, even for the last setting |
| `ceiling` | Each trace gets its own optimal legal batches and stops |

Beating the shared schedule leaves open the possibility of better stopping.
If `candidate_minus_wave_ceiling` is positive beyond rounding error, **no
stopping rule on these same whole waves can match the candidate's reward**.
For example, with two roots a whole wave spends both probes. Choosing one
root can beat that bound even by luck. Partial batches or grid changes also
count as departures from the reference. This comparison cannot establish
better routing or gains on unseen worlds.

`stopping_gap_closed` is (stopping − exhaustive) / (ceiling − exhaustive)
per trace. Numerically zero gaps (at most 1e-12 or 32 units in the last place
of the penalty weight, whichever is larger) give `null` and are excluded from this mean.
`gap_traces` counts the included traces. The fraction can be negative.

With `--attribute`, each recorded batch and final stop incurs the reduction
in the best reward still attainable after committing to it. These losses sum
to `candidate_gap` (ceiling − candidate reward). They depend on the recorded
beta order. A zero loss means some optimal continuation was still possible
given earlier commitments. Computing the ceiling again per decision takes
longer, so this breakdown is optional.

## Why the controls are exact

The report uses the [DREAM-RSI objective](https://arxiv.org/html/2609.14858v2#S3)
as implemented by the repository. The frontier calculation is related to
[two-dimensional hypervolume subset selection](https://doi.org/10.1145/2576768.2598276).
Here the feasible endpoints depend on branch precedence, committed batches
and workers, and every nonempty setting pays a penalty.

For a trace of N cells, the area in [the evaluator](../heuristic_search/eval.py) is the sum of
the best attainment available at each budget from 0 through N−1, divided by N.
Subtract the archived penalty weight times mean rounds per probe over all
nonempty runs, including dominated ones. An all-empty sweep has penalty ratio
one. Each batch of size b costs ceil(b / workers) rounds.

**Stopping.** For successive cutoffs i ≤ j, wave attainment a and cumulative
probes p, the additional area is `(a[j] − a[i]) × (1 − p[j]/N)`. Subtract
the endpoint's share of the penalty and average this edge over training
traces. Maximizing the previous value plus that edge gives the best path
of K stops ending at each wave. Use the final wave for the shared control
or maximize over all last waves for the per-trace bound. Sorting the stops
preserves reward. Empty runs cannot improve the optimum. Replace them with
copies of the active cutoff with the lowest mean penalty, or take the first
wave if all were empty. With T traces and maximum training depth D, this
takes O((T + K) D²) time and O(K D) extra DP space after building the curves.

**Hindsight.** After a fixed prefix, let each remaining chain have length
Lᵢ. In r more rounds at most `min(r × workers, Σ min(r, Lᵢ))` probes fit.
Any count from r through this bound can reach the best cell within depth r.
Take that cell and its ancestors, pad with other chain prefixes, then place
each chain in distinct least-loaded rounds in time order. The loads differ
by at most one, so no round exceeds the worker cap. A wide batch can itself
be split into worker-sized rounds at the same cost. Thus all relevant
endpoints are covered without enumerating batch sequences.

The second dynamic program considers budgets in decreasing order, tracking
the previous attainment and available runs. It prices every remaining run
at its minimum rounds per probe and charges the excess for frontier points.
This bounds the reward of any sweep from above. Filling unused slots with
minimum-cost runs can only increase area, making the optimum attainable.
Fixed runs contribute a known frontier, so only area above it counts. A
partly committed run gets its own endpoint set. With S distinct attainable
levels, the frontier calculation takes O(K N S) time per ceiling.

The [exhaustive checks](../../../tests/test_hindsight.py) enumerate actual
`TraceEnv` batches and compare conditional optima with the repository scorer.
[Stopping tests](../../../tests/test_replay_diagnostics.py) enumerate whole-wave
schedules. A [selection example](../../../tests/test_replay_selection.py)
shows a sweep winner that exceeds the whole-wave bound, yet has lower
mean attainment at every fixed beta with identical probe counts.
