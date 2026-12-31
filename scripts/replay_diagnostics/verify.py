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

"""Cross-check hindsight with real replay and an independent exhaustive search."""

import json
import os
import sys
from collections import Counter
from functools import cache
from itertools import accumulate, combinations, combinations_with_replacement, product
from math import ceil
from pathlib import Path
from random import Random
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dream_rsi.env import TraceEnv
from dream_rsi.env.trace.raw import CellRaw, RawTrace
from dream_rsi.env.trace_store import TraceStore, scaffold_grid_nodes
from dream_rsi.learning.heuristic_search.eval import _pareto_summary
from dream_rsi.learning.replay_diagnostics import hindsight


def compare(errors, key, actual, expected):
    error = abs(actual - expected)
    if not error < 2e-12:
        raise AssertionError(f"{key}: got {actual}, expected {expected}")
    errors[key] = max(errors[key], error)


def check_sweep(world, workers, weight, episodes, expected, errors):
    k = len(episodes)
    actual = hindsight.ceiling(world, workers, k, weight, fixed=episodes)
    compare(errors, "fully_fixed", actual, expected)
    losses = hindsight.attribution(world, workers, episodes, weight)
    for episode, row in zip(episodes, losses, strict=True):
        if len(row) != len(episode) + 1 or not all(x >= 0 for x in row):
            raise AssertionError(f"invalid losses {row} for {episode}")
    optimum = hindsight.ceiling(world, workers, k, weight)
    compare(errors, "loss_sum", sum(map(sum, losses)), optimum - actual)


def replay_paths(world, workers):
    nodes = scaffold_grid_nodes(
        Path("toy"), max_width=len(world), max_refine=max(map(len, world)) - 1
    )
    for node in nodes:
        chain = world[node.branch]
        if node.attempt < len(chain):
            node.raw = CellRaw(evaluated=True, combined_score=chain[node.attempt])
    raw = RawTrace(1, "", "", 0, CellRaw(), nodes)
    env = TraceEnv(TraceStore.from_raw(raw), "replay", max_workers=workers)
    todo = [()]
    paths = {}
    while todo:
        episode = todo.pop()
        env.reset()
        for batch in episode:
            legal = {env.meta(c).branch: c for c in env.legal_actions()}
            env.probe_batch([legal[i] for i in batch])
        paths[episode] = env.budget_spent, env.effective_sequential_rounds, env.best_so_far
        # Any wider batch splits into worker-sized batches at the same cost.
        legal = sorted(env.meta(c).branch for c in env.legal_actions())
        for size in range(1, min(workers, len(legal)) + 1):
            todo.extend(episode + (batch,) for batch in combinations(legal, size))
    return paths


def replay_reward(sweep, n):
    grid = []
    for i, (budget, rounds, best) in enumerate(sweep):
        row = {
            "name": "toy",
            "n_evaluated": n,
            "run_best": 1.0,
            "total_budget": budget,
            "effective_sequential_rounds": rounds,
            "best": best,
        }
        grid.append({"status": "ok", "beta": i, "per_trace": [row]})
    return _pareto_summary(grid)["reward"]


def rectangular_ceiling(curve, schedules, width, weight):
    """Independent check for full grids with one worker per branch.

    Enumerate ordered depths, pricing each score increment separately.
    A run reaching depth d can attain the best through d in exactly d rounds
    at any budget from d to width*d. The proof in README.md explains why
    optimizing those budgets independently gives the exact sweep optimum.
    """
    score = [0.0, *curve]
    n = width * len(curve)
    price = weight / len(schedules[0])
    gains = {}
    for d in range(1, len(score)):
        for prev in range(d + 1):
            delta = score[d] - score[prev]
            gains[prev, d] = max(
                delta * (1 - b / n) - price * d / b for b in range(d, width * d + 1)
            )
    return max(sum(gains[i, j] for i, j in zip((0,) + s, s)) for s in schedules)


def replay_check(world, workers, rng, counts, errors):
    paths = replay_paths(world, workers)
    representative = {outcome: path for path, outcome in paths.items()}
    points = sorted(representative)
    weight = rng.choice([0.0, 0.05, 0.30, 1.0])
    n = sum(map(len, world))
    with patch.dict(os.environ, DRSI_REPLAY_PARALLELISM_PENALTY=str(weight)):
        rewards = {s: replay_reward(s, n) for s in combinations_with_replacement(points, 3)}
    counts["world_worker_pairs"] += 1
    counts["paths"] += len(paths)
    counts["sweep_multisets"] += len(rewards)
    compare(errors, "free", hindsight.ceiling(world, workers, 3, weight), max(rewards.values()))
    counts["ceiling_checks"] += 1

    if workers == len(world) and len(set(map(len, world))) == 1:
        curve = list(accumulate(map(max, zip(*world, strict=True)), max))
        schedules = list(combinations_with_replacement(range(1, len(curve) + 1), 3))
        bound = rectangular_ceiling(curve, schedules, workers, weight)
        compare(errors, "rectangular", bound, max(rewards.values()))
        counts["rectangular_checks"] += 1

    # Three runs. Lock zero or one complete runs, then test every prefix of
    # the next run. Permuting the endpoints does not affect the reward.
    for locked in ((), (rng.choice(points),)):
        fixed = tuple(representative[p] for p in locked)
        best = {}
        for point in points:
            tails = combinations_with_replacement(points, 2 - len(locked))
            best[point] = max(rewards[tuple(sorted(locked + (point,) + tail))] for tail in tails)
        for prefix in paths:
            expected = max(best[p] for ep, p in paths.items() if ep[: len(prefix)] == prefix)
            actual = hindsight.ceiling(world, workers, 3, weight, fixed=fixed, prefix=prefix)
            compare(errors, "prefix", actual, expected)
            counts["prefix_checks"] += 1
            counts["ceiling_checks"] += 1

    episodes = tuple(rng.choices(list(paths), k=3))
    expected = rewards[tuple(sorted(paths[ep] for ep in episodes))]
    check_sweep(world, workers, weight, episodes, expected, errors)
    counts["ceiling_checks"] += 1  # All three runs fixed.


def direct_reward(sweep, n, weight):
    """Integrate over integer budgets, independently of the repository scorer."""
    ratios = [r / b for b, r, _ in sweep if b]
    area = sum(max((a for b, _, a in sweep if b <= t), default=0.0) for t in range(n)) / n
    return area - weight * (sum(ratios) / len(ratios) if ratios else 1.0)


def random_check(rng, counts, errors):
    n = rng.randrange(2, 10)
    width = rng.randrange(1, min(5, n) + 1)
    chains = [[] for _ in range(width)]
    for i in range(n):
        chain = rng.choice(chains)
        chain.append(1.0 if i == 0 else rng.choice([rng.random(), 0.1, 0.2, 0.7, 0.95, 0.0, 1.0]))
    for chain in chains:
        rng.shuffle(chain)
    world = tuple(map(tuple, chains))
    workers = rng.randint(1, 6)
    weight = rng.choice([0.05, 0.5, 2.0, 5.0, 0.0, 1.1, 10.0, 0.7])
    start = (0,) * width

    @cache
    def choices(taken):
        # Include batches wider than the worker cap as well as narrow ones.
        legal = [i for i, d in enumerate(taken) if d < len(world[i])]
        return [
            (batch, tuple(d + (i in batch) for i, d in enumerate(taken)))
            for size in range(1, len(legal) + 1)
            for batch in combinations(legal, size)
        ]

    def endpoint(taken, rounds):
        best = max((s for i, d in enumerate(taken) for s in world[i][:d]), default=0.0)
        return sum(taken), rounds, best

    @cache
    def endings(taken, rounds):
        # STOP is legal at every prefix. Keep even dominated outcomes.
        points = {endpoint(taken, rounds)}
        for batch, after in choices(taken):
            points.update(endings(after, rounds + ceil(len(batch) / workers)))
        return points

    def run():
        episode, taken, rounds = (), start, 0
        for _ in range(rng.randint(0, n)):
            if not choices(taken):
                break
            batch, taken = rng.choice(choices(taken))
            episode += (batch,)
            rounds += ceil(len(batch) / workers)
        return episode, taken, rounds

    k = rng.randint(1, 6)
    free = rng.randint(0, min(2, k - 1))
    runs = [run() for _ in range(k)]
    fixed = tuple(ep for ep, _, _ in runs[: k - free - 1])
    locked = tuple(endpoint(d, r) for _, d, r in runs[: len(fixed)])
    prefix, taken, rounds = runs[len(fixed)]
    continuation = endings(taken, rounds)
    best = float("-inf")
    for extras in combinations_with_replacement(endings(start, 0), free):
        for point in continuation:
            counts["sweep_combinations"] += 1
            best = max(best, direct_reward(locked + extras + (point,), n, weight))
    actual = hindsight.ceiling(world, workers, k, weight, fixed=fixed, prefix=prefix)
    compare(errors, "prefix", actual, best)

    episodes = tuple(ep for ep, _, _ in runs)
    observed = direct_reward([endpoint(d, r) for _, d, r in runs], n, weight)
    check_sweep(world, workers, weight, episodes, observed, errors)
    counts["cases"] += 1
    counts["decisions"] += sum(len(ep) + 1 for ep in episodes)


def main():
    replay, replay_errors = Counter(), Counter()
    rng = Random(718)
    for shape in ((2, 2), (2, 1, 1), (3, 1)):
        for scores in product((0.0, 0.5, 1.0), repeat=4):
            if max(scores) == 1.0:
                it = iter(scores)
                world = tuple(tuple(next(it) for _ in range(d)) for d in shape)
                for workers in range(1, len(shape) + 1):
                    replay_check(world, workers, rng, replay, replay_errors)
    random, random_errors = Counter(), Counter()
    rng = Random(236127)
    for _ in range(800):
        random_check(rng, random, random_errors)
    if replay["ceiling_checks"] != 33670 or random["sweep_combinations"] != 542168:
        raise AssertionError(f"unexpected workload: {replay}, {random}")
    print(
        json.dumps(
            {
                "replay": {**replay, "max_abs_error": replay_errors},
                "randomized": {**random, "max_abs_error": random_errors},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
