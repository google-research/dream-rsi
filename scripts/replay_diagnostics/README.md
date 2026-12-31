# Reproduce the replay diagnostics

Run from the repository root. No API keys, agents, GPUs or previously
generated traces are needed. The two scripts print JSON to standard output
and exit nonzero on a failed check. Only the optional task setup downloads
benchmark files.

## Verify the optimizers

```sh
python -B scripts/replay_diagnostics/verify.py
```

[verify.py](verify.py) needs only Python 3.10+ and this checkout. It checks
the implementation in two ways, with absolute error required below 2e-12.

- **Replay enumeration** uses the actual `TraceEnv` and `_pareto_summary`.
  It enumerates normalized four-cell grids with scores in {0, 0.5, 1},
  branch lengths (2,2), (2,1,1) or (3,1), and worker limits from one to
  the branch count. For each of 455 cases it considers three runs. It
  verifies the free optimum, every prefix before and after fixing a run,
  and one fully fixed sweep. That gives 455 + 32,760 + 455 = **33,670
  ceiling checks**. Batches wider than the cap can be split at equal cost
  here. Seed 718 determines penalty weights and sampled commitments.
- **Randomized enumeration** walks the state space of counts revealed
  per branch, including empty runs and batches wider than the worker cap.
  It computes area directly at every integer budget. Seed 236127 gives
  800 cases with 2–9 cells and 1–6 settings. It scores **542,168
  combinations** across the cases, comparing the best completion in each
  case to the conditional ceiling. Both checks also verify that losses are
  nonnegative and sum to the gap.

The [selection regression](../../tests/test_replay_selection.py) uses the
actual evaluator and selector. Run it with pytest installed.

```sh
python -m pytest -q tests/test_replay_selection.py
```

It checks the two policies' probe counts, worker penalties, scores, fixed-beta
means and archived files before and after analysis. With 110 cells, the
whole-wave frontier improves at probes 10 and 30. Its bound is
`(0.1 × 100 + 0.9 × 80) / 110 − 0.05 / 10 = 0.74045…`.

## Regenerate the optional task study

Use a Linux checkout (including WSL) and an isolated Python environment.
The task evaluators import the Unix `resource` module. The following
versions reproduce the reference run on Python 3.14.4.

```sh
python -m pip install numpy==2.3.5 psutil==7.2.2
bash scripts/fetch_tasks.sh sums_diffs circle_packing_26 autocorrelation_third
python -B scripts/replay_diagnostics/study.py
```

[grids.py](grids.py) verifies the evaluator files produced by the
[repository fetch script](../fetch_tasks.sh) at its default SimpleTES pin.
It calls the scoring and validation functions directly. Each branch starts
a local search using NumPy seed `[20261231, task, grid, branch]`, all indices
zero-based in table order. It flips integer set members, moves circle
centers or perturbs discretized heights, respectively. Each branch samples
4, 8, 16 or 32 proposals per refinement and retains its best candidate.
These generated grids favor early success. They measure replay behavior
under this construction and cannot establish live agent speedups.

[study.py](study.py) creates temporary archives with ten branches, eleven
waves, ten workers, five betas (0, 0.25, 0.5, 0.75, 1) and penalty weight
0.05. For each task it enumerates all 1,001 nondecreasing schedules that
exhaust at the last setting on grids 0–9. It implements the winner as a
policy and runs the evaluator and `learning diagnose --fit-worlds 10
--attribute`. On grids 10–49 it checks the following.

- The fitted schedule matches enumeration. The policy's default execution
  log matches exhaustive parallel-refine event by event.
- The wave ceiling matches the best of all 3,003 schedules per grid, including
  repeats and early stops at the final setting. This gives **360,360 schedule
  evaluations** across 120 held-out grids.
- The full hindsight ceiling matches the independent calculation below.
  The decision losses sum to the remaining gap.

| Task | Fitted waves | Fixed | Fitted | Wave ceiling | Hindsight | Mean gap closed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sum–Difference | 1, 2, 5, 8, 11 | 0.8915 | 0.8927 | 0.8940 | 0.9712 | 92.0% |
| Circle Packing 26 | 1, 2, 4, 7, 11 | 0.7706 | 0.7750 | 0.7861 | 0.9426 | 82.3% |
| Autocorrelation | 1, 3, 5, 8, 11 | 0.8576 | 0.8572 | 0.8640 | 0.9585 | 89.5% |

Fixed uses waves [1, 2, 3, 6, 11]. Exhaustion scores −0.005 on every grid.
Average `(fitted − exhaustive) / (hindsight − exhaustive)` over individual
grids before rounding. The fixed schedule slightly exceeds the fitted one
on Autocorrelation. Floating-point details of local search may vary across
platforms. Each run checks the optimizer against its own generated grids.

## Independent rectangular-grid check

This check applies only when every branch has equal depth and the worker
limit equals the width W. Let A(d) be the best normalized score in the
first d waves. An episode reaching depth d spends between d and Wd probes
and takes at least d rounds. At any such budget b, one can attain A(d) in
exactly d rounds by taking a chain containing that score through depth d
and padding with prefixes of the other branches.

For each nondecreasing list of K depths, start with A(0) = 0. For adjacent
depths i, d, maximize the following term over integer b from d through Wd.

```text
(A(d) − A(i)) × (1 − b/N) − (weight/K) × d/b
```

The budgets can be optimized independently. For any chosen budgets the
actual frontier earns each increment by its assigned budget, possibly
earlier, so the sum cannot exceed the true optimum. Conversely, take an
optimal frontier in increasing budget order. Each endpoint can attain A(d)
at the same budget with no greater penalty. Replace unused or dominated
settings by exhaustive runs, which have minimum penalty. The resulting
ordered frontier is covered by the enumeration and achieves the optimum.
The verifier also checks this calculation against exhaustive replay on
the two-by-two grids.
