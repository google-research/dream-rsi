# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only diagnostics for one archived replay sweep. Never imports a candidate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean

from dream_rsi.env.trace.raw import load_raw_scores, raw_trace_to_trace
from dream_rsi.learning.heuristic_search.eval import _MIN_EVAL_FOR_AUC, _pareto_summary
from dream_rsi.learning.heuristic_search.workflow import _round_eval_returncodes
from dream_rsi.learning.replay_diagnostics import hindsight, stopping
from dream_rsi.learning.trace_pool import list_pool_traces

Chains = dict[int, tuple[float, ...]]


def _chains(path: Path, n: int, best: float) -> Chains:
    """Check the chain assumption before using the scheduling theorem."""
    try:
        raw = load_raw_scores(path)
        trace = raw_trace_to_trace(raw)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid raw trace {path}: {exc}") from exc
    if len(raw.nodes) != len(trace.nodes) or trace.best_score != best:
        raise ValueError(f"inconsistent node ids or run best in {path}")
    chains = {}
    for branch in trace.branches:
        scores = []
        parent = None
        for node in trace.branch_chain(branch):
            if not node.evaluated:
                continue
            if node.attempt != len(scores) or node.parent_id != parent:
                raise ValueError(f"expected consecutive evaluated chains in {path}")
            if not math.isfinite(node.score):
                raise ValueError(f"non-finite score in {path}")
            scores.append(node.score)
            parent = node.id
        if scores:
            chains[branch] = tuple(scores)
    if sum(map(len, chains.values())) != n or max(map(max, chains.values())) != best:
        raise ValueError(f"evaluated cells disagree with the sweep in {path}")
    return chains


def _check_default(run: dict, chains: Chains, n: int, workers: int) -> None:
    """The default has no event log. Check necessary conditions on its summary."""
    h = run["heuristic"]
    sizes = h["batch_sizes"]
    budget, best = h["total_budget"], h["best"]
    if (
        not 0 <= budget <= n
        or not 0 <= best <= run["run_best"]
        or any(not isinstance(b, int) or not 1 <= b <= len(chains) for b in sizes)
        or sum(sizes) != budget
        or len(sizes) != h["decision_rounds"]
        or sum(math.ceil(b / workers) for b in sizes) != h["effective_sequential_rounds"]
        or (best > 0 and not any(best in chain[: len(sizes)] for chain in chains.values()))
        or (budget == n and best != run["run_best"])
    ):
        raise ValueError(f"invalid default endpoint for {run['trace']}")


def _episode(record: dict, row: dict, chains: Chains, workers: int) -> hindsight.Episode:
    """Validate recorded decisions against their actual cells and sweep endpoint."""
    if (
        record["schema_version"] != 1
        or record["mode"] != "replay"
        or record["max_parallelism"] != workers
        or record["n_evaluated"] != row["n_evaluated"]
        or record["run_best"] != row["run_best"]
    ):
        raise ValueError("episode metadata differs from sweep")
    indices = {branch: i for i, branch in enumerate(chains)}
    used = dict.fromkeys(chains, 0)
    batches = []
    best = 0.0
    rounds = 0
    for event in record["events"]:
        batch = event["batch"]
        if event["parallelism"]["worker_cap"] != workers:
            raise ValueError("per-batch worker overrides are unsupported")
        branches = tuple(c["branch"] for c in batch)
        if not branches or len(set(branches)) != len(branches):
            raise ValueError("expected a nonempty batch of distinct branches")
        for i, cell, outcome in zip(branches, batch, event["outcomes"], strict=True):
            if i not in used or cell["attempt"] != used[i] or used[i] >= len(chains[i]):
                raise ValueError("attempt outside the next recorded frontier")
            score = chains[i][used[i]]
            if (
                outcome["branch"] != cell["branch"]
                or outcome["attempt"] != cell["attempt"]
                or score != outcome["score"]
            ):
                raise ValueError("recorded outcome differs from frozen trace")
            used[i] += 1
            best = max(best, score)
        rounds += math.ceil(len(batch) / workers)
        batches.append(tuple(indices[b] for b in branches))
    final = record["final"]
    if not (
        row["total_budget"] == final["budget"] == sum(used.values())
        and row["decision_rounds"] == final["decision_rounds"] == len(batches)
        and row["effective_sequential_rounds"] == final["effective_sequential_rounds"] == rounds
        and row["batch_sizes"] == final["batch_sizes"] == list(map(len, batches))
        and row["best"] == final["best"] == best
    ):
        raise ValueError("episode differs from sweep endpoint")
    return tuple(batches)


def _load_worlds(
    sweep: dict, default: dict, trace_pool: Path | None
) -> tuple[dict[str, dict], dict[str, Chains]]:
    """Join the default run and sweep by trace, retaining the evaluator's planning order."""
    if default["status"] != "ok" or any(g["status"] != "ok" for g in sweep["grid"]):
        raise ValueError("diagnostics require a complete, successful replay and sweep")
    if default["method_file"] != sweep["method_file"]:
        raise ValueError("default and sweep refer to different methods")
    workers = sweep["max_parallelism"]
    weight = sweep["parallelism_penalty_weight"]
    betas = sweep["betas"]
    if not betas or len(set(betas)) != len(betas) or [g["beta"] for g in sweep["grid"]] != betas:
        raise ValueError("expected one sweep row per distinct beta")
    if (
        not isinstance(workers, int)
        or workers < 1
        or weight < 0
        or not all(map(math.isfinite, [weight, *betas]))
    ):
        raise ValueError("invalid worker limit, penalty or beta")

    runs = default["traces"] if default.get("trace_pool") else [default]
    names = [r["name"] for r in sweep["grid"][0]["per_trace"]]
    if (
        len(set(names)) != len(names)
        or len(names) != len(runs)
        or any([r["name"] for r in g["per_trace"]] != names for g in sweep["grid"])
    ):
        raise ValueError("inconsistent trace lists")
    defaults = dict(zip(names, runs))
    paths = {p.parent.name: p for p in list_pool_traces(trace_pool)} if trace_pool else {}
    worlds = {}
    for i, (name, run) in enumerate(defaults.items()):
        points = [g["per_trace"][i] for g in sweep["grid"]]
        n, best = points[0]["n_evaluated"], points[0]["run_best"]
        if (
            run["status"] != "ok"
            or run.get("name", name) != name
            or run.get("max_parallelism", workers) != workers
            or run.get("n_evaluated", n) != n
            or run["run_best"] != best
            or any(p["n_evaluated"] != n or p["run_best"] != best for p in points)
            or not math.isfinite(best)
        ):
            raise ValueError(f"inconsistent trace metadata for {name}")
        if n < _MIN_EVAL_FOR_AUC or best <= 0:
            continue
        if trace_pool and name not in paths:
            raise ValueError(f"trace {name} missing from {trace_pool}")
        path = paths[name] if trace_pool else Path(run["trace"])
        worlds[name] = _chains(path, n, best)
        _check_default(run, worlds[name], n, workers)
    return defaults, worlds


def _read_episodes(
    results: Path, sweep: dict, defaults: dict, worlds: dict[str, Chains]
) -> dict[str, tuple[hindsight.Episode, ...]]:
    """Stream the verbose event logs, keeping only the branch indices."""
    pending = {(row["name"], g["beta"]): row for g in sweep["grid"] for row in g["per_trace"]}
    episodes = {}
    with (results / "policy_execution_traces.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            name = record["name"]
            key = (name, record["beta"])
            if key not in pending or record["trace"] != defaults[name]["trace"]:
                raise ValueError(f"unexpected or duplicate replay episode {key}")
            row = pending.pop(key)
            if name in worlds:
                try:
                    episodes[key] = _episode(record, row, worlds[name], sweep["max_parallelism"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"invalid replay episode {key}: {exc}") from exc
    if pending or sweep["n_execution_episodes"] != len(defaults) * len(sweep["betas"]):
        raise ValueError("incomplete replay episodes")
    return {name: tuple(episodes[name, beta] for beta in sweep["betas"]) for name in worlds}


def _candidate_rewards(sweep: dict, names: set[str]) -> dict[str, float]:
    """Rescore the validated endpoints. Use only unweighted fields from today's scorer."""
    saved = sweep["pareto"]
    scored = _pareto_summary(sweep["grid"])
    weight = sweep["parallelism_penalty_weight"]
    if (
        not names
        or saved["n_traces_scored"] != len(names)
        or saved["parallelism_weight"] != weight
        or {row["name"] for row in saved["per_trace"]} != names
    ):
        raise ValueError("no scorable worlds or inconsistent sweep summary")
    rewards = {}
    for row, actual in zip(saved["per_trace"], scored["per_trace"], strict=True):
        if (
            any(row[key] != actual[key] for key in ("name", "run_best", "n_evaluated"))
            or not math.isclose(row["auc"], actual["auc"], abs_tol=1e-12)
            or not math.isclose(row["parallel_penalty"], actual["parallel_penalty"], abs_tol=1e-12)
        ):
            raise ValueError(f"could not reconstruct archived reward for {row['name']}")
        rewards[row["name"]] = actual["auc"] - weight * actual["parallel_penalty"]
    if not all(
        math.isclose(saved[key], actual, abs_tol=1e-12)
        for key, actual in (
            ("auc", scored["auc"]),
            ("parallel_penalty", scored["parallel_penalty"]),
            ("reward", fmean(rewards.values())),
        )
    ):
        raise ValueError("archived pool reward does not match the per-world rewards")
    return rewards


def _by_beta(grid: list[dict], names: set[str]) -> list[dict]:
    result = []
    for g in grid:
        selected = [r for r in g["per_trace"] if r["name"] in names]
        result.append(
            {
                "beta": g["beta"],
                "attainment": fmean(r["best"] / r["run_best"] for r in selected),
                "probes": fmean(r["total_budget"] for r in selected),
            }
        )
    return result


def diagnose(
    results: Path,
    *,
    fit_worlds: int | None = None,
    attribute: bool = False,
    trace_pool: Path | None = None,
) -> dict:
    """Fit a shared schedule on the first fit_worlds scorable worlds, or all in sample."""
    results = results.resolve()
    history = results.parent.parent
    if results.name == "proposal_results" and (history / "workflow_index.jsonl").is_file():
        codes = _round_eval_returncodes(history.parent, history.name)
        if codes.get(results.parent.name) != 0:
            raise ValueError("no successful evaluation recorded for this round")
    sweep = json.loads((results / "beta_sweep.json").read_text(encoding="utf-8"))
    default = json.loads((results / "heuristic_eval.json").read_text(encoding="utf-8"))
    defaults, raw = _load_worlds(sweep, default, trace_pool)
    episodes = _read_episodes(results, sweep, defaults, raw)
    rewards = _candidate_rewards(sweep, set(raw))
    worlds = {
        name: tuple(
            tuple(max(0.0, score / defaults[name]["run_best"]) for score in chain)
            for chain in chains.values()
        )
        for name, chains in raw.items()
    }
    if fit_worlds is not None and not 0 < fit_worlds < len(worlds):
        raise ValueError("--fit-worlds must leave at least one training and one test world")
    train = list(worlds)[:fit_worlds]
    test = list(worlds)[fit_worlds or 0 :]
    workers = sweep["max_parallelism"]
    weight = sweep["parallelism_penalty_weight"]
    betas = sweep["betas"]
    k = len(betas)
    curves = {name: stopping.wave_curve(world, workers) for name, world in worlds.items()}
    stops = stopping.fit_stops([curves[name] for name in train], k, weight)

    per_trace = []
    fractions = []
    for name in test:
        candidate = rewards[name]
        world, curve = worlds[name], curves[name]
        optimum = hindsight.ceiling(world, workers, k, weight)
        exhaustive = stopping.score_stops(curve, (None,), weight)
        control = stopping.score_stops(curve, stops, weight)
        # Relax sharing and the final exhaustive run for a genuine upper bound
        # on any stopping policy that preserves full parallel-refine waves.
        wave_stops = stopping.fit_stops([curve], k, weight, exhaust=False)
        wave_ceiling = stopping.score_stops(curve, wave_stops, weight)
        tol = max(1e-12, 32 * math.ulp(weight))
        if max(control, exhaustive) > wave_ceiling + tol:
            raise ValueError(f"stopping reward exceeds the wave ceiling for {name}")
        if max(candidate, wave_ceiling) > optimum + tol:
            raise ValueError(f"replay reward exceeds the hindsight ceiling for {name}")
        h = defaults[name]["heuristic"]
        metrics = {
            "name": name,
            "default_probes": h["total_budget"],
            "default_attainment": h["best"] / defaults[name]["run_best"],
            "candidate_reward": candidate,
            "exhaustive_reward": exhaustive,
            "stopping_reward": control,
            "candidate_minus_stopping": candidate - control,
            "wave_ceiling": wave_ceiling,
            "candidate_minus_wave_ceiling": candidate - wave_ceiling,
            "ceiling": optimum,
            "candidate_gap": max(0.0, optimum - candidate),
        }
        fraction = None
        if optimum - exhaustive > tol:
            fraction = (control - exhaustive) / (optimum - exhaustive)
            fractions.append(fraction)
        metrics["stopping_gap_closed"] = fraction
        if attribute:
            costs = hindsight.attribution(world, workers, episodes[name], weight)
            if not math.isclose(
                sum(map(sum, costs)), metrics["candidate_gap"], abs_tol=tol * sum(map(len, costs))
            ):
                raise ValueError(f"decision losses do not sum to the candidate gap for {name}")
            metrics["losses"] = [
                {"beta": beta, "batches": row[:-1], "stop": row[-1]}
                for beta, row in zip(betas, costs)
            ]
        per_trace.append(metrics)

    mean = {
        key: fmean(row[key] for row in per_trace)
        for key in per_trace[0]
        if key not in ("name", "losses", "stopping_gap_closed")
    }
    mean["stopping_gap_closed"] = fmean(fractions) if fractions else None
    return {
        "schema_version": 1,
        "control_evaluation": "in_sample" if fit_worlds is None else "held_out",
        "max_parallelism": workers,
        "parallelism_penalty_weight": weight,
        "fit_traces": train,
        "skipped_traces": [name for name in defaults if name not in worlds],
        "stopping_waves": list(stops),
        "gap_traces": len(fractions),
        "by_beta": _by_beta(sweep["grid"], set(test)),
        "mean": mean,
        "per_trace": per_trace,
    }
