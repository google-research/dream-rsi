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

"""Cross-check the stopping control and the archive-only diagnostics command."""

import json
import sys
from itertools import combinations_with_replacement
from statistics import fmean

import pytest

from dream_rsi.cli import learning
from dream_rsi.env import TraceEnv
from dream_rsi.env.trace.raw import CellRaw, RawTrace, write_raw_scores
from dream_rsi.env.trace_store import TraceStore, scaffold_grid_nodes
from dream_rsi.learning.allocate import allocate_learning_workspace
from dream_rsi.learning.heuristic_search import eval as evaluator
from dream_rsi.learning.replay_diagnostics import stopping
from dream_rsi.learning.replay_diagnostics.report import diagnose
from dream_rsi.policy.baseline import ParallelRefineMethod


def _raw(path, world):
    nodes = scaffold_grid_nodes(path, max_width=len(world), max_refine=max(map(len, world)) - 1)
    for node in nodes:
        if node.attempt < len(world[node.branch]):
            node.raw = CellRaw(evaluated=True, combined_score=world[node.branch][node.attempt])
    return RawTrace(1, "", "", 0, CellRaw(), nodes)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_shared_stopping_matches_all_whole_wave_schedules(tmp_path, monkeypatch, k):
    # Different lengths, dominated points, a zero, a regression and a wave wider than W.
    worlds = [((0.1, 0.0, 1.0, 0.4), (0.7,), (0.0, 0.9)), ((0.1, 1.0), (0.2,))]
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", "0.3")
    curves = [stopping.wave_curve(world, 2) for world in worlds]
    events = []
    for world in worlds:
        env = TraceEnv(TraceStore.from_raw(_raw(tmp_path, world)), "replay", max_workers=2)
        ParallelRefineMethod().solve(env)
        events.append(env.execution_trace()["events"])

    def replay_reward(stops):
        grid = []
        for i, stop in enumerate(stops):
            rows = []
            for j, history in enumerate(events):
                last = history[min(stop or len(history), len(history)) - 1]
                rows.append(
                    {
                        "name": str(j),
                        "total_budget": last["after"]["budget"],
                        "best": last["after"]["best"],
                        "effective_sequential_rounds": last["parallelism"][
                            "effective_sequential_rounds_total"
                        ],
                        "run_best": 1.0,
                        "n_evaluated": history[-1]["after"]["budget"],
                    }
                )
            grid.append({"status": "ok", "beta": i, "per_trace": rows})
        return evaluator._pareto_summary(grid)["reward"]

    schedules = combinations_with_replacement(range(1, 5), k - 1)
    optimum = max(replay_reward(s + (None,)) for s in schedules)
    chosen = stopping.fit_stops(curves, k, 0.3)
    assert len(chosen) == k and chosen[-1] is None
    assert replay_reward(chosen) == pytest.approx(optimum)
    assert fmean(stopping.score_stops(c, chosen, 0.3) for c in curves) == pytest.approx(optimum)
    unrestricted = stopping.fit_stops(curves, k, 0.3, exhaust=False)
    bound = max(replay_reward(s) for s in combinations_with_replacement(range(1, 5), k))
    assert replay_reward(unrestricted) == pytest.approx(bound)


def test_repeating_a_cutoff_can_strictly_improve_reward():
    # One long branch and nine roots. Paying for thin waves worsens parallelism.
    curve = stopping.wave_curve(((1.0,) * 11,) + ((0.0,),) * 9, workers=10)
    stops = stopping.fit_stops([curve], 5, 0.05)
    assert stops == (1, 1, 1, 1, None)
    assert stopping.score_stops(curve, stops, 0.05) == pytest.approx(0.4905)
    with pytest.raises(ValueError, match="one-based"):
        stopping.score_stops(curve, (0,), 0.05)


def test_proposer_files_exclude_offline_diagnostics(tmp_path, mini_raw_trace_file):
    job = allocate_learning_workspace(mini_raw_trace_file, dest=tmp_path / "job")
    copied = job / "dream_rsi" / "learning"
    assert (copied / "heuristic_search" / "eval.py").is_file()
    assert not (copied / "replay_diagnostics").exists()
    assert not list(copied.rglob("hindsight.py"))


def _archive(tmp_path, monkeypatch, method, *inputs):
    results = tmp_path / "results"
    monkeypatch.setenv("DRSI_REPLAY_BETA_GRID", "0,0.5,1")
    monkeypatch.setenv("DRSI_REPLAY_MAX_WORKERS", "2")
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", "0.1")
    monkeypatch.delenv("DRSI_REPLAY_TRACE_POOL", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.py",
            str(method),
            *map(str, inputs),
            "--result-dir",
            str(results),
            "--beta-sweep",
        ],
    )
    assert evaluator.main() == 0
    return results


def test_single_trace_cli_reads_archive_without_running_method(
    tmp_path, mini_raw_trace_file, baseline_policy_file, monkeypatch, capsys
):
    results = _archive(tmp_path, monkeypatch, baseline_policy_file, mini_raw_trace_file)
    baseline_policy_file.unlink()
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", "100")
    monkeypatch.setenv("DRSI_REPLAY_MAX_WORKERS", "1")
    capsys.readouterr()
    assert learning.main(["diagnose", "--results", str(results), "--attribute"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["control_evaluation"] == "in_sample"
    assert report["max_parallelism"] == 2
    assert report["stopping_waves"][-1] is None
    (row,) = report["per_trace"]
    assert row["candidate_reward"] == row["exhaustive_reward"] == -0.05
    assert row["stopping_reward"] == pytest.approx((0.5 / 0.9) * 0.5 - 0.05)
    assert row["wave_ceiling"] == pytest.approx(row["stopping_reward"])
    assert row["default_probes"] == 4 and row["default_attainment"] == 1
    assert [loss["beta"] for loss in row["losses"]] == [0, 0.5, 1]
    gap = sum(sum(loss["batches"]) + loss["stop"] for loss in row["losses"])
    assert gap == pytest.approx(row["ceiling"] - row["candidate_reward"])
    assert report["gap_traces"] == 1
    assert row["stopping_gap_closed"] == pytest.approx(
        (row["stopping_reward"] - row["exhaustive_reward"]) / gap
    )


def test_default_can_differ_from_every_beta(tmp_path, mini_raw_trace_file, monkeypatch):
    method = tmp_path / "method.py"
    method.write_text("""
from dream_rsi.policy.api import LLMDesignedMethod, SimResult, finalize_result

class OptimalPolicy(LLMDesignedMethod):
    def solve(self, env, budget=None):
        env.reset()
        if "beta" not in self.config:
            env.probe_batch(env.legal_actions())
        return finalize_result(env, SimResult())
""")
    results = _archive(tmp_path, monkeypatch, method, mini_raw_trace_file)
    report = diagnose(results, attribute=True)
    assert report["mean"]["default_probes"] == 2
    assert report["mean"]["default_attainment"] == pytest.approx(0.5 / 0.9)
    assert all(r["probes"] == 0 for r in report["by_beta"])
    assert report["mean"]["candidate_reward"] == -0.1
    assert all(not r["batches"] for r in report["per_trace"][0]["losses"])


def test_no_gap_when_only_final_cell_scores(tmp_path, baseline_policy_file, monkeypatch):
    path = tmp_path / "raw_scores.json"
    write_raw_scores(_raw(tmp_path, ((0.0, 1.0),)), path)
    report = diagnose(_archive(tmp_path, monkeypatch, baseline_policy_file, path))
    assert report["mean"]["ceiling"] == pytest.approx(-0.1)
    assert report["gap_traces"] == 0
    assert report["mean"]["stopping_gap_closed"] is None
    assert report["per_trace"][0]["stopping_gap_closed"] is None


def test_stopping_alone_cannot_match_a_partial_wave(tmp_path, monkeypatch):
    # Even with perfect knowledge, a whole wave spends both probes. A policy
    # that happens to open only the best root can exceed that upper bound.
    method = tmp_path / "method.py"
    method.write_text("""
from dream_rsi.policy.api import LLMDesignedMethod, SimResult, finalize_result

class OptimalPolicy(LLMDesignedMethod):
    def solve(self, env, budget=None):
        env.reset()
        env.probe(env.legal_actions()[0])
        return finalize_result(env, SimResult())
""")
    path = tmp_path / "raw_scores.json"
    write_raw_scores(_raw(tmp_path, ((1.0,), (0.1,))), path)
    report = diagnose(_archive(tmp_path, monkeypatch, method, path))
    assert report["mean"]["candidate_reward"] == pytest.approx(0.4)
    assert report["mean"]["wave_ceiling"] == pytest.approx(-0.05)
    assert report["mean"]["candidate_minus_wave_ceiling"] == pytest.approx(0.45)
    # At the optimum one setting opens that root and the two dominated
    # settings use both workers to reduce the average parallelism penalty.
    assert report["mean"]["ceiling"] == pytest.approx(0.5 - 0.1 * (1 + 0.5 + 0.5) / 3)
    assert report["mean"]["candidate_gap"] == pytest.approx(1 / 30)


def test_later_scores_change_the_optimum_but_cannot_change_the_fit(
    tmp_path, baseline_policy_file, monkeypatch
):
    pool = tmp_path / "pool"
    early = (0.9, 1.0, 1.0, 1.0, 1.0, 1.0)
    late = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    for i, chain in enumerate((early, late)):
        write_raw_scores(_raw(tmp_path, (chain,)), pool / f"iter{i}" / "raw_scores.json")
    results = _archive(tmp_path, monkeypatch, baseline_policy_file, "--trace-pool", pool)
    assert diagnose(results)["stopping_waves"] == [1, 4, None]
    held_out = diagnose(results, fit_worlds=1)
    assert held_out["stopping_waves"] == [1, 2, None]
    assert held_out["mean"]["stopping_reward"] == pytest.approx(-0.1)


def test_chronological_fit_skips_degenerate_traces_and_exhausts_deeper_holdout(
    tmp_path, baseline_policy_file, monkeypatch
):
    pool = tmp_path / "pool"
    for name, chain in [
        ("_current", (0.2, 0.4, 0.6, 0.8, 1.0)),
        ("iter10", (0.2, 0.5, 0.9, 1.0)),
        ("iter1", (0.0, 0.0)),
        ("iter2", (0.5, 0.6, 1.0)),
        ("iter0", (1.0,)),
    ]:
        write_raw_scores(_raw(tmp_path, (chain,)), pool / name / "raw_scores.json")
    results = _archive(tmp_path, monkeypatch, baseline_policy_file, "--trace-pool", pool)
    moved = pool.rename(tmp_path / "relocated")
    report = diagnose(results, fit_worlds=1, trace_pool=moved)
    assert report["control_evaluation"] == "held_out"
    assert report["fit_traces"] == ["iter2"]
    assert report["stopping_waves"] == [1, 2, None]
    assert report["skipped_traces"] == ["iter0", "iter1"]
    assert [r["name"] for r in report["per_trace"]] == ["iter10", "_current"]
    # The actual policy stops after two attempts. The control always exhausts at beta=1.
    assert report["mean"]["default_attainment"] == pytest.approx(0.45)
    assert report["per_trace"][-1]["stopping_reward"] == pytest.approx(0.2 * 0.8 + 0.2 * 0.6 - 0.1)
    with pytest.raises(ValueError, match="fit-worlds"):
        diagnose(results, fit_worlds=3, trace_pool=moved)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_episode",
        "changed_trace",
        "failed_beta",
        "bad_parent",
        "stale_default",
        "wrong_outcome",
        "worker_override",
        "bad_reward",
        "impossible_default",
        "malformed_raw",
        "inconsistent_penalty",
    ],
)
def test_inconsistent_archives_fail_without_partial_report(
    damage, tmp_path, mini_raw_trace_file, baseline_policy_file, monkeypatch, capsys
):
    results = _archive(tmp_path, monkeypatch, baseline_policy_file, mini_raw_trace_file)
    if damage == "missing_episode":
        (results / "policy_execution_traces.jsonl").write_text("")
    elif damage == "malformed_raw":
        mini_raw_trace_file.write_text("[]")
    elif damage in ("stale_default", "impossible_default"):
        file = results / "heuristic_eval.json"
        default = json.loads(file.read_text())
        if damage == "stale_default":
            default["method_file"] = "another_method.py"
        else:
            default["heuristic"].update(
                total_budget=0, batch_sizes=[], decision_rounds=0, effective_sequential_rounds=0
            )
        file.write_text(json.dumps(default))
    elif damage in ("wrong_outcome", "worker_override"):
        file = results / "policy_execution_traces.jsonl"
        episodes = [json.loads(line) for line in file.read_text().splitlines()]
        event = episodes[0]["events"][0]
        if damage == "wrong_outcome":
            event["outcomes"][0]["branch"] = 42
        else:
            event["parallelism"]["worker_cap"] = 10
        file.write_text("\n".join(map(json.dumps, episodes)))
    elif damage in ("failed_beta", "bad_reward", "inconsistent_penalty"):
        file = results / "beta_sweep.json"
        sweep = json.loads(file.read_text())
        if damage == "failed_beta":
            sweep["grid"][0]["status"] = "error"
        elif damage == "inconsistent_penalty":
            # The scalar reward still matches after offsetting both terms.
            row = sweep["pareto"]["per_trace"][0]
            row["auc"] += 0.01
            row["parallel_penalty"] += 0.1
        else:
            sweep["pareto"]["reward"] += 0.1
        file.write_text(json.dumps(sweep))
    else:
        raw = json.loads(mini_raw_trace_file.read_text())
        if damage == "changed_trace":
            raw["nodes"][0]["raw"]["combined_score"] = 0.1
        else:
            raw["nodes"][2]["parent_id"] = "b1_a0"
        mini_raw_trace_file.write_text(json.dumps(raw))
    capsys.readouterr()
    assert learning.main(["diagnose", "--results", str(results)]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "cannot diagnose" in captured.err
