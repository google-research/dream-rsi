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

"""A sweep winner can lose at every fixed beta, even with equal probe counts."""

import json
import sys

import pytest

from dream_rsi.env.trace.raw import CellRaw, RawTrace, write_raw_scores
from dream_rsi.env.trace_store import scaffold_grid_nodes
from dream_rsi.learning.heuristic_search import eval as evaluator
from dream_rsi.learning.heuristic_search import workflow
from dream_rsi.learning.replay_diagnostics.report import diagnose

_POLICY = """
from dream_rsi.policy.api import LLMDesignedMethod, SimResult, finalize_result

class OptimalPolicy(LLMDesignedMethod):
    def solve(self, env, budget=None):
        env.reset()
        for _ in range(2):
            env.probe_batch(env.legal_actions())
        obs = env.observed()
        parents = {c: obs[env.meta(c).parent_id] for c in env.legal_actions()}

        def rank(key):
            return {c: i for i, c in enumerate(sorted(parents, key=key))}

        quality = rank(lambda c: parents[c].score)
        momentum = rank(lambda c: parents[c].delta_vs_parent)
        high_beta = self.config.get("beta", 0.5) >= 0.5
        if BALANCED:
            priority = {c: min(quality[c], momentum[c]) for c in parents}
        else:
            priority = momentum if high_beta else quality
        order = sorted(parents, key=lambda c: (priority[c], quality[c]), reverse=True)
        env.probe_batch(order[:3 if high_beta else 2])
        return finalize_result(env, SimResult())
"""


def test_diagnose_exposes_fixed_beta_rank_reversal(tmp_path, monkeypatch):
    monkeypatch.setenv("DRSI_REPLAY_BETA_GRID", "0,0.25,0.5,0.75,1")
    monkeypatch.setenv("DRSI_REPLAY_MAX_WORKERS", "10")
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", "0.05")
    monkeypatch.setenv("DRSI_REPLAY_TARGET", "run_best")

    # In both worlds the first two waves give opposite quality and momentum
    # rankings. Each predicts one winner. The middle ranks do well in both.
    pool = tmp_path / "pool"
    for i, winner in enumerate((9, 0)):
        path = pool / f"iter{i:03d}" / "raw_scores.json"
        nodes = scaffold_grid_nodes(path.parent, max_width=10, max_refine=10)
        for node in nodes:
            b = node.branch
            peak = 1.0 if b == winner else (0.8 if b in (4, 5) else 0.1)
            scores = (0.01 * (b + 1), 0.06 + 0.004 * b, peak)
            node.raw = CellRaw(True, scores[min(node.attempt, 2)], 1, 1)
            node.status = "done"
        write_raw_scores(RawTrace(1, ".", "", 1, CellRaw(True, 0.01, 1, 1), nodes), path)

    results = []
    for i, is_balanced in enumerate((True, False)):
        folder = tmp_path / "history" / f"r{i:04d}_20260101_010101_00000000"
        folder.mkdir(parents=True)
        method = folder / "method.py"
        method.write_text(_POLICY.replace("BALANCED", str(is_balanced)), encoding="utf-8")
        results.append(folder / "proposal_results")
        argv = ["eval.py", str(method), "--trace-pool", str(pool), "--beta-sweep"]
        monkeypatch.setattr(sys, "argv", argv + ["--result-dir", str(results[-1])])
        rc = evaluator.main()
        qualified, reason, _ = workflow._qualification_reason(folder, eval_returncode=rc)
        assert qualified, reason
        with (folder.parent / "workflow_index.jsonl").open("a", encoding="utf-8") as index:
            index.write(json.dumps({"round_id": folder.name, "eval_returncode": rc}) + "\n")

    def snapshot():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()
        }

    selected = workflow._select_best_round(tmp_path, "history", "method.py")
    assert selected["round_index"] == 1
    before = snapshot()
    balanced, specialist = map(diagnose, results)
    assert snapshot() == before
    assert workflow._select_best_round(tmp_path, "history", "method.py") == selected

    # All runs take three worker rounds. The balanced policy attains 0.8
    # at 22 probes on both traces. The specialist reaches 1 at 22 on the
    # first trace and improves from 0.1 to 1 at 23 on the second.
    penalty = (2 * 3 / 22 + 3 * 3 / 23) / 5
    balanced_area = 0.8 * 88 / 110
    specialist_area = (88 + 0.1 * 88 + 0.9 * 87) / (2 * 110)
    assert selected["reward"] == pytest.approx(specialist_area - 0.05 * penalty, abs=1e-12)
    # Even clairvoyant stopping on whole waves can only improve twice,
    # from 0 to 0.1 after 10 probes and from 0.1 to 1 after 30 probes.
    wave_bound = (0.1 * 100 + 0.9 * 80) / 110 - 0.05 / 10
    assert balanced["mean"]["candidate_reward"] < wave_bound < selected["reward"]
    for path, report, attainment, area in (
        (results[0], balanced, 0.8, balanced_area),
        (results[1], specialist, 0.55, specialist_area),
    ):
        sweep = json.loads((path / "beta_sweep.json").read_text(encoding="utf-8"))
        assert sweep["pareto"]["parallel_penalty"] == pytest.approx(penalty, abs=1e-12)
        assert sweep["pareto"]["auc"] == pytest.approx(area, abs=1e-12)
        assert report["mean"]["candidate_reward"] == pytest.approx(area - 0.05 * penalty, abs=1e-12)
        assert report["mean"]["wave_ceiling"] == pytest.approx(wave_bound)
        assert report["mean"]["default_attainment"] == pytest.approx(attainment)
        assert report["mean"]["default_probes"] == 23
        assert [r["beta"] for r in report["by_beta"]] == [0, 0.25, 0.5, 0.75, 1]
        assert [r["probes"] for r in report["by_beta"]] == [22, 22, 23, 23, 23]
        assert [r["attainment"] for r in report["by_beta"]] == pytest.approx([attainment] * 5)

    # A failed evaluation can leave readable results in the archive.
    with (tmp_path / "history" / "workflow_index.jsonl").open("a", encoding="utf-8") as index:
        index.write(json.dumps({"round_id": results[1].parent.name, "eval_returncode": 1}) + "\n")
    with pytest.raises(ValueError, match="successful evaluation"):
        diagnose(results[1])
