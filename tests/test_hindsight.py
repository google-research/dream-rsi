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

"""Check exact hindsight values against exhaustive TraceEnv replay and scoring."""

from itertools import combinations, combinations_with_replacement
from math import inf
from pathlib import Path

import pytest

from dream_rsi.env import TraceEnv
from dream_rsi.env.trace.raw import CellRaw, RawTrace
from dream_rsi.env.trace_store import TraceStore, scaffold_grid_nodes
from dream_rsi.learning.heuristic_search.eval import _pareto_summary
from dream_rsi.learning.replay_diagnostics.hindsight import attribution, ceiling


def _stops(world, workers):
    """Replay every possible sequence of batches, allowing STOP at every prefix."""
    nodes = scaffold_grid_nodes(
        Path("toy"), max_width=len(world), max_refine=max(map(len, world)) - 1
    )
    for node in nodes:
        chain = world[node.branch]
        if node.attempt < len(chain):
            node.raw = CellRaw(evaluated=True, combined_score=chain[node.attempt])
    raw = RawTrace(1, "", "", 0, CellRaw(), nodes)
    env = TraceEnv(TraceStore.from_raw(raw), "replay", max_workers=workers)
    pending = [()]
    outcomes = {}
    while pending:
        episode = pending.pop()
        env.reset()
        for batch in episode:
            legal = {env.meta(c).branch: c for c in env.legal_actions()}
            env.probe_batch([legal[b] for b in batch])
        outcomes[episode] = env.budget_spent, env.best_so_far, env.effective_sequential_rounds
        branches = [env.meta(c).branch for c in env.legal_actions()]
        # TraceEnv accepts wide batches and charges multiple sequential rounds.
        for size in range(1, len(branches) + 1):
            pending.extend(episode + (batch,) for batch in combinations(branches, size))
    return outcomes


def _reward(n, points):
    grid = []
    for i, (budget, best, rounds) in enumerate(points):
        row = {
            "name": "toy",
            "best": best,
            "total_budget": budget,
            "effective_sequential_rounds": rounds,
            "n_evaluated": n,
            "run_best": 1.0,
        }
        grid.append({"status": "ok", "beta": i, "per_trace": [row]})
    return _pareto_summary(grid)["reward"]


@pytest.mark.parametrize(
    "world, workers, k, weight",
    [
        (((0.2, 1.0), (0.5, 0.0)), 1, 2, 0.0),
        (((0.0, 1.0), (0.8,), (), (0.8,)), 2, 3, 0.7),
        (((0.6, 0.2, 1.0), (0.0,)), 3, 3, 0.05),
        (((0.25, 0.1, 1.0), (0.7,), (0.8,)), 2, 4, 0.3),
        (((0.5, 1.0), (0.0,)), 2, 5, 0.05),
        (((0.0, 1.0), (0.4, 0.3)), 2, 3, 2.0),
    ],
)
def test_conditional_ceiling_matches_exhaustive_replay(world, workers, k, weight, monkeypatch):
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", str(weight))
    outcomes = _stops(world, workers)
    points = set(outcomes.values())
    root, refined = ((0,),), ((0,), (0,))
    for fixed in ((), ((),), (root,), (root, refined)):
        if len(fixed) == k:
            continue
        # The scorer is symmetric in the remaining beta slots, so each
        # multiset covers every possible ordering of those episodes.
        locked = tuple(outcomes[ep] for ep in fixed)
        best = {}
        for sweep in combinations_with_replacement(points, k - len(fixed)):
            reward = _reward(sum(map(len, world)), locked + sweep)
            for point in sweep:
                best[point] = max(best.get(point, -inf), reward)
        for prefix in outcomes:
            expected = max(
                best[point] for ep, point in outcomes.items() if ep[: len(prefix)] == prefix
            )
            actual = ceiling(world, workers, k, weight, fixed=fixed, prefix=prefix)
            assert actual == pytest.approx(expected, abs=1e-12)


def test_attribution_prices_batches_and_stop(monkeypatch):
    monkeypatch.setenv("DRSI_REPLAY_PARALLELISM_PENALTY", "0.05")
    world = ((0.1, 1.0), (0.75,))
    outcomes = _stops(world, 2)
    # With one beta the best choice is branch 1 alone. Committing to
    # branch 0 leaves its refinement available until the policy stops.
    single = ((0,),)
    losses = attribution(world, 2, (single,), 0.05)
    assert losses[0] == pytest.approx([0.5 - 1 / 3, 1 / 3 - 0.1 * 2 / 3])

    for episodes in (((), ()), (single, (), ((0, 1), (0,)))):
        losses = attribution(world, 2, episodes, 0.05)
        assert list(map(len, losses)) == [len(ep) + 1 for ep in episodes]
        assert all(loss >= -1e-12 for row in losses for loss in row)
        observed = _reward(3, [outcomes[ep] for ep in episodes])
        gap = ceiling(world, 2, len(episodes), 0.05) - observed
        assert sum(map(sum, losses)) == pytest.approx(gap, abs=1e-12)


@pytest.mark.parametrize("width, depth", [(10, 11), (32, 20)])
def test_paper_size_grids(width, depth):
    # Only the cheapest perfect batch adds area. Other betas can fill all
    # workers. A wider first batch may buy enough parallelism to pay its cost.
    world = ((1.0,) * depth,) * width
    result = ceiling(world, width, 5, 0.05)
    expected = max(
        1 - b / (width * depth) - 0.05 * (1 / b + 4 / width) / 5 for b in range(1, width + 1)
    )
    assert result == pytest.approx(expected, abs=1e-12)
