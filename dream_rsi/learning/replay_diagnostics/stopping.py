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

"""A shared stopping-only control for the exhaustive parallel-refine baseline."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest
from math import ceil, isfinite
from statistics import fmean
from typing import NamedTuple

from dream_rsi.learning.heuristic_search.eval import _trace_auc
from dream_rsi.learning.replay_diagnostics.hindsight import World


class Point(NamedTuple):
    probes: int
    attainment: float
    rounds: int


Curve = tuple[Point, ...]
Stops = tuple[int | None, ...]


def wave_curve(world: World, workers: int) -> Curve:
    """Whole dependency waves. A worker-limited wave still has only one endpoint."""
    if workers < 1:
        raise ValueError("need a positive worker limit")
    probes = rounds = 0
    best = 0.0
    points = []
    for layer in zip_longest(*world):
        scores = [s for s in layer if s is not None]
        probes += len(scores)
        rounds += ceil(len(scores) / workers)
        best = max(best, max(scores))
        points.append(Point(probes, best, rounds))
    return tuple(points)


def _at(curve: Curve, wave: int | None) -> Point:
    # None means exhaust, even when a held-out world is deeper than the fit pool.
    if wave is None or wave >= len(curve):
        return curve[-1]
    if wave < 1:
        raise ValueError("wave cutoffs are one-based")
    return curve[wave - 1]


def score_stops(curve: Curve, stops: Stops, weight: float) -> float:
    """Score one shared schedule, including the cost of dominated settings."""
    points = [_at(curve, stop) for stop in stops]
    area, _ = _trace_auc(
        [(p.probes, p.attainment, i) for i, p in enumerate(points)], curve[-1].probes
    )
    return area - weight * fmean(p.rounds / p.probes for p in points)


def fit_stops(curves: Sequence[Curve], k: int, weight: float, *, exhaust: bool = True) -> Stops:
    """Maximize mean replay reward over k ordered whole-wave cutoffs.

    The shared control always exhausts at the last setting. For a per-world
    upper bound, exhaust=False allows even that setting to stop early.
    Repeats are legal and can strictly improve the penalty on ragged grids.
    Shorter traces saturate at their final wave. Ties favor earlier cutoffs.

    For increasing stops i, j both work and best-so-far are nondecreasing.
    Hence only the attainment increment since i adds area at j. This gives an
    additive edge cost even for plateaus and ragged traces. For T curves of
    at most D waves, time is O((T + k) D²) and DP storage is O(k D).
    """
    if k < 1 or not curves or not all(curves):
        raise ValueError("need a positive sweep size and nonempty training curves")
    if weight < 0 or not isfinite(weight):
        raise ValueError("need a finite nonnegative penalty weight")
    depth = max(map(len, curves))

    def gain(i: int, j: int) -> float:
        values = []
        for curve in curves:
            before = _at(curve, i).attainment if i else 0.0
            p = _at(curve, j)
            area = (p.attainment - before) * (1 - p.probes / curve[-1].probes)
            values.append(area - weight / k * p.rounds / p.probes)
        return fmean(values)

    # best[t][j] ends at j after t stops. Compute smaller t first so that
    # the i == j transition is available. Only one column of edges is needed.
    best = [[0.0] * (depth + 1) for _ in range(k + 1)]
    parents = [[0] * (depth + 1) for _ in range(k + 1)]
    for j in range(1, depth + 1):
        edges = [gain(i, j) for i in range(j + 1)]
        best[1][j] = edges[0]
        for t in range(2, k + 1):
            i = max(range(1, j + 1), key=lambda i: best[t - 1][i] + edges[i])
            parents[t][j] = i
            best[t][j] = best[t - 1][i] + edges[i]

    j = depth if exhaust else max(range(1, depth + 1), key=best[k].__getitem__)
    stops: list[int | None] = [None if exhaust else j]
    for t in range(k, 1, -1):
        j = parents[t][j]
        stops.append(j)
    return tuple(reversed(stops))
