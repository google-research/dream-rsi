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

"""Exact hindsight bounds for the replay objective on disjoint branch chains.

Each branch stores its reachable scores normalized by the world's best. A batch
names branches, advancing each by one cell. The optimizer has perfect foresight
and may choose any sweep with distinct cells, atomic batches and a fixed worker
cap. Only scalar diagnostics leave it.
"""

from __future__ import annotations

from math import ceil, inf, isfinite, ulp
from typing import NamedTuple

World = tuple[tuple[float, ...], ...]
Batch = tuple[int, ...]
Episode = tuple[Batch, ...]


class _Point(NamedTuple):
    probes: int
    rounds: int
    best: float


def _consume(world: World, workers: int, episode: Episode) -> tuple[_Point, World]:
    used = [0] * len(world)
    rounds = 0
    best = 0.0
    for batch in episode:
        if not batch or len(set(batch)) != len(batch):
            raise ValueError("a batch must contain distinct branches and be nonempty")
        rounds += ceil(len(batch) / workers)
        for i in batch:
            if not 0 <= i < len(world) or used[i] >= len(world[i]):
                raise ValueError("batch exceeds the recorded branch support")
            best = max(best, world[i][used[i]])
            used[i] += 1
    left = tuple(chain[n:] for chain, n in zip(world, used))
    return _Point(sum(used), rounds, best), left


def _endpoints(world: World, workers: int, prefix: Episode) -> list[_Point]:
    """Keep the best score at each cost, omitting repeated scores at higher rounds.

    In r waves we can take at most r cells per remaining chain and rW overall.
    Every budget from r to this limit can include the best cell up to depth r.
    Pad its ancestors and itself with prefixes, distributing each chain across distinct
    least-loaded waves, in time order. Loads stay balanced and no wave exceeds W.
    Larger batches charged as several waves can always be split this way too.
    """
    start, left = _consume(world, workers, prefix)
    points = [start] if prefix else []
    lengths = [len(chain) for chain in left]
    last_round = max(max(lengths), ceil(sum(lengths) / workers))
    best, capacity = start.best, 0
    for r in range(1, last_round + 1):
        old_best = best
        for chain in left:
            if len(chain) >= r:
                best = max(best, chain[r - 1])
        first = r if best > old_best else capacity + 1
        capacity = min(workers * r, sum(min(r, n) for n in lengths))
        points.extend(
            _Point(start.probes + b, start.rounds + r, best) for b in range(first, capacity + 1)
        )
    return points


def _extend(
    dest: list[float], later: list[float], area: list[float], prices: dict[int, float]
) -> None:
    """Prepend one frontier point to a solution using strictly larger budgets."""
    # For prior level i, maximize area[j] - area[i] + later[j] - price[j]
    # over j > i. A running suffix maximum handles all i in one pass.
    gain = -inf
    for i in reversed(range(len(area))):
        dest[i] = max(dest[i], gain - area[i])
        if i in prices:
            gain = max(gain, area[i] + later[i] - prices[i])


def ceiling(
    world: World,
    workers: int,
    k: int,
    weight: float,
    *,
    fixed: tuple[Episode, ...] = (),
    prefix: Episode = (),
) -> float:
    """Maximum reward with the first episodes fixed and the next begun at prefix.

    The k episodes share the world's budget and score normalizers. Each is a
    separate replay, so no episode consumes another's cells. A fixed empty
    episode is excluded from the average penalty, as in _pareto_summary.
    """
    n = sum(map(len, world))
    if n < 2 or any(not 0.0 <= a <= 1.0 for chain in world for a in chain):
        raise ValueError("expected at least two probes with normalized scores in [0, 1]")
    if workers < 1 or k < 1 or not isfinite(weight) or weight < 0:
        raise ValueError("expected positive workers and k, and finite weight >= 0")
    current = int(bool(prefix))
    free = k - len(fixed) - current
    if free < 0:
        raise ValueError("too many committed episodes")
    known = [_consume(world, workers, ep)[0] for ep in fixed if ep]
    # An unconstrained empty run is dominated by opening a maximally parallel
    # root batch, whose rounds/probe ratio is minimal among all legal runs.
    active = len(known) + free + current
    if not active:
        return -weight
    scale = weight / active
    base = -scale * sum(p.rounds / p.probes for p in known)

    # F[b] is the attainment the fixed runs already supply at budget b.
    frontier = [0.0] * (n + 1)
    for p in known:
        frontier[p.probes] = max(frontier[p.probes], p.best)
    for b in range(1, n):
        frontier[b] = max(frontier[b], frontier[b - 1])
    base += sum(frontier[:n]) / n
    if not free and not current:
        return base

    # Charge every remaining run its minimum penalty up front, then pay only
    # the excess for selected frontier points. This upper bounds every sweep.
    # Filling unused slots with minimum-penalty runs can only add area, so the
    # optimum is achievable even when some runs are dominated.
    choices = [
        _endpoints(world, workers, ()) if free else [],
        _endpoints(world, workers, prefix) if current else [],
    ]
    levels = sorted({0.0} | {p.best for points in choices for p in points})
    index = {a: i for i, a in enumerate(levels)}
    free_prices: dict[int, dict[int, float]] = {}
    current_prices: dict[int, dict[int, float]] = {}
    for count, points, table in zip((free, current), choices, (free_prices, current_prices)):
        if count:
            minimum = min(p.rounds / p.probes for p in points)
            base -= scale * count * minimum
            for p in points:
                table.setdefault(p.probes, {})[index[p.best]] = scale * (
                    p.rounds / p.probes - minimum
                )

    # dp[f, c][i] is the best extra reward above prior level i with at most
    # f free runs and c continuations of the one partially committed episode.
    # area[i] integrates (level_i - F)_+ from b to n. Only increments above
    # both F and the previous level contribute. Descend in counts to prevent
    # using the same budget twice. O(k * n * number of levels) for this sweep.
    area = [0.0] * len(levels)
    dp = {(f, c): area.copy() for f in range(free + 1) for c in range(current + 1)}
    for b in reversed(range(1, n)):
        for i, a in enumerate(levels):
            area[i] += max(0.0, a - frontier[b]) / n
        for f, c in reversed(dp):
            if f and b in free_prices:
                _extend(dp[f, c], dp[f - 1, c], area, free_prices[b])
            if c and b in current_prices:
                _extend(dp[f, c], dp[f, c - 1], area, current_prices[b])
    return base + dp[free, current][0]


def attribution(
    world: World, workers: int, episodes: tuple[Episode, ...], weight: float
) -> list[list[float]]:
    """Return the ceiling lost to each batch and final stop, in supplied run order.

    Each commitment narrows the feasible set. Losses telescope to the hindsight
    ceiling minus observed reward. Changing episode order can redistribute loss.
    """
    k = len(episodes)
    value = ceiling(world, workers, k, weight)
    losses = []
    for i, episode in enumerate(episodes):
        row = []
        for j in range(1, len(episode) + 2):
            stop = j > len(episode)
            updated = ceiling(
                world,
                workers,
                k,
                weight,
                fixed=episodes[: i + 1] if stop else episodes[:i],
                prefix=() if stop else episode[:j],
            )
            # Do not silently hide genuine violations of monotonicity.
            if updated > value + max(1e-12, 32 * ulp(weight)):
                raise ValueError("committing a decision increased the hindsight ceiling")
            row.append(max(0.0, value - updated))
            value = updated
        losses.append(row)
    return losses
