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

"""Seeded local searches for the optional replay study. No agent calls."""

import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Hash the files produced by scripts/fetch_tasks.sh at the repository's
# SimpleTES pin, after removal of the optional construction logging hook.
DIGESTS = {
    "sums_diffs": "4cca74c964d1fd0cad40e2d57ece56881d5eca17fbab3a4e73765774abe051dc",
    "circle_packing_26": "332dd2138e81c9febe0227ea68156eaf0d598bf9ed82810a9858ffe3d0cb5430",
    "autocorrelation_third": "8ffcc76e3ec4508dec89317e1a5d3c74295a3304174f8efd63323c2c8b276b4b",
}
SEED = 20261231
WIDTH, DEPTH = 10, 11


def evaluator(task):
    path = Path(__file__).resolve().parents[2] / "tasks" / task / "evaluator.py"
    if (
        not path.is_file()
        or hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != DIGESTS[task]
    ):
        raise SystemExit(f"Missing or modified {path}. Run bash scripts/fetch_tasks.sh {task}")
    return SimpleNamespace(**runpy.run_path(str(path)))


def sums_diffs(rng, task):
    size = int(rng.integers(18, 80))
    members = np.flatnonzero(rng.random(size) < rng.uniform(0.32, 0.79))
    initial = set(members.tolist()) | {0, size - 1}

    def propose(values, depth, step):
        return values ^ set(rng.integers(1, size - 1, 1 + step % 3).tolist())

    def score(values):
        return task.evaluate_sums_diffs_solution(values)["c_value"]

    return initial, propose, score, None


def circle_packing(rng, task):
    initial = rng.uniform(0.04, 0.96, (26, 2))

    def propose(centers, depth, step):
        trial = centers.copy()
        i = rng.integers(26)
        trial[i] = np.clip(trial[i] + rng.normal(0, 0.12 / (1 + depth * 0.35), 2), 0.01, 0.99)
        return trial

    def circles(centers):
        distances = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(2)
        nearest = np.sqrt((distances + np.eye(26)).min(1))
        wall = np.minimum(centers, 1 - centers).min(1)
        return np.column_stack((centers, np.minimum(wall, nearest / 2)))

    def score(centers):
        return task.compute_score(circles(centers))

    def validate(centers):
        valid, error = task.validate_solution(circles(centers))
        if not valid:
            raise ValueError(error)

    return initial, propose, score, validate


def autocorrelation(rng, task):
    size = int(rng.choice([16, 24, 40, 64, 96]))
    initial = rng.lognormal(0, rng.uniform(0.2, 1.3), size)

    def propose(heights, depth, step):
        trial = heights.copy()
        indices = rng.integers(size, size=1 + step % 5)
        trial[indices] *= np.exp(rng.normal(0, 0.65 / (1 + depth * 0.25), len(indices)))
        return trial

    def score(heights):
        return task.BENCHMARK / task.verify_c3_solution(heights)

    return initial, propose, score, None


def _chain(rng, state, propose, score, validate):
    """Keep the best candidate after each round, accepting ties."""
    best = score(state)
    effort = int(rng.choice([4, 8, 16, 32]))
    for wave in range(DEPTH):
        if wave:
            for step in range(effort):
                candidate = propose(state, wave - 1, step)
                value = score(candidate)
                if value >= best:
                    state, best = candidate, value
        if validate:
            validate(state)
        yield float(best)


def generate(count):
    tasks = [
        ("sums_diffs", sums_diffs),
        ("circle_packing_26", circle_packing),
        ("autocorrelation_third", autocorrelation),
    ]
    for task_id, (name, search) in enumerate(tasks):
        task = evaluator(name)
        worlds = []
        for i in range(count):
            grid = []
            for b in range(WIDTH):
                rng = np.random.default_rng([SEED, task_id, i, b])
                grid.append(tuple(_chain(rng, *search(rng, task))))
            worlds.append(tuple(grid))
        yield name, worlds
