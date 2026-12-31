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

"""Regenerate the stopping study from the pinned math tasks. See README.md."""

import json
import math
import os
import subprocess
import sys
from itertools import accumulate, combinations_with_replacement
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

if sys.platform == "win32":
    raise SystemExit(
        "The optional task evaluators require Unix resource support. Use Linux or WSL."
    )

from grids import DEPTH, SEED, WIDTH, generate
from verify import rectangular_ceiling

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dream_rsi.env.trace.raw import CellRaw, RawTrace, write_raw_scores
from dream_rsi.env.trace_store import scaffold_grid_nodes
from dream_rsi.learning.heuristic_search.eval import evaluate_on_trace
from dream_rsi.learning.heuristic_search.workflow import baseline_incumbent_source

TRAIN, TEST = 10, 40
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
WEIGHT = 0.05
GEOMETRIC = (1, 2, 3, 6, DEPTH)

# Implement the independently enumerated schedule as an actual policy.
# A missing beta (the default run) always takes the last setting.
CONTROL = """
from dream_rsi.policy.baseline import ParallelRefineMethod

class OptimalPolicy(ParallelRefineMethod):
    def __init__(self, config=None):
        super().__init__(config)
        waves = {waves!r}
        self.max_refine = waves[self.config.get("beta", 1.0)] - 1
"""


def check(label, actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"{label}: {actual} != {expected}")


def reward(curve, stops):
    """Integrate between consecutive stops, independently of both production DPs.

    Every wave on these rectangular grids uses all workers exactly once.
    A stop at j supplies curve[j-1] until the next stop or exhaustion.
    """
    area = sum(curve[j - 1] * (end - j) for j, end in zip(stops, stops[1:] + (DEPTH,)))
    return area / DEPTH - WEIGHT / WIDTH


def archive(root, worlds):
    curves = []
    for i, world in enumerate(worlds):
        folder = root / "pool" / f"iter{i:03}"
        nodes = scaffold_grid_nodes(folder, max_width=WIDTH, max_refine=DEPTH - 1)
        for node in nodes:
            node.raw = CellRaw(True, world[node.branch][node.attempt], 1, 1)
            node.status = "done"
        trace = RawTrace(1, "", "", 1, CellRaw(True, 0.0), nodes)
        write_raw_scores(trace, folder / "raw_scores.json")
        best = list(accumulate(map(max, zip(*world, strict=True)), max))
        curves.append([v / best[-1] for v in best])
    return curves


def run_cli(root, policy):
    env = dict(
        os.environ,
        DRSI_REPLAY_BETA_GRID=",".join(map(str, BETAS)),
        DRSI_REPLAY_MAX_WORKERS=str(WIDTH),
        DRSI_REPLAY_TARGET="run_best",
        DRSI_REPLAY_PARALLELISM_PENALTY=str(WEIGHT),
    )
    python = [sys.executable, "-B", "-m"]
    results = root / "results"
    subprocess.run(
        [
            *python,
            "dream_rsi.learning.heuristic_search.eval",
            policy,
            "--trace-pool",
            root / "pool",
            "--beta-sweep",
            "--result-dir",
            results,
        ],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads(
        subprocess.check_output(
            [
                *python,
                "dream_rsi",
                "learning",
                "diagnose",
                "--results",
                results,
                "--fit-worlds",
                str(TRAIN),
                "--attribute",
            ],
            cwd=ROOT,
            env=env,
        )
    )


def default_log(policy, trace):
    run = evaluate_on_trace(
        policy, trace, target_spec="run_best", parallelism=WIDTH, include_execution_trace=True
    )
    if run["status"] != "ok" or run["heuristic"]["batch_sizes"] != [WIDTH] * DEPTH:
        raise AssertionError(f"unexpected default run on {trace}")
    return run["execution_trace"]


def study(root, worlds):
    curves = archive(root, worlds)
    schedules = list(combinations_with_replacement(range(1, DEPTH + 1), len(BETAS)))
    training = [s for s in schedules if s[-1] == DEPTH]
    stops = max(training, key=lambda s: fmean(reward(c, s) for c in curves[:TRAIN]))
    baseline = root / "baseline.py"
    baseline.write_text(baseline_incumbent_source({"max_width": WIDTH, "max_refine": DEPTH - 1}))
    policy = root / "control.py"
    policy.write_text(CONTROL.format(waves=dict(zip(BETAS, stops, strict=True))))
    report = run_cli(root, policy)
    if (
        report["fit_traces"] != [f"iter{i:03}" for i in range(TRAIN)]
        or report["stopping_waves"] != [*stops[:-1], None]
        or len(report["per_trace"]) != TEST
    ):
        raise AssertionError("unexpected fit, schedule or split")

    fractions, ceilings, wave_ceilings = [], [], []
    for i, row in enumerate(report["per_trace"], TRAIN):
        name = f"iter{i:03}"
        trace = root / "pool" / name / "raw_scores.json"
        if row["name"] != name or default_log(baseline, trace) != default_log(policy, trace):
            raise AssertionError(f"unexpected trace or changed default on {name}")
        curve = curves[i]
        fitted = reward(curve, stops)
        check("policy", row["candidate_reward"], fitted)
        check("stopping", row["stopping_reward"], fitted)
        wave_ceilings.append(max(reward(curve, s) for s in schedules))
        check("wave ceiling", row["wave_ceiling"], wave_ceilings[-1])
        bound = rectangular_ceiling(curve, schedules, WIDTH, WEIGHT)
        check("hindsight ceiling", row["ceiling"], bound)
        ceilings.append(bound)
        check("exhaustive", row["exhaustive_reward"], -WEIGHT / WIDTH)
        loss = sum(sum(item["batches"]) + item["stop"] for item in row["losses"])
        check("loss sum", loss, bound - fitted)
        fractions.append((fitted + WEIGHT / WIDTH) / (bound + WEIGHT / WIDTH))
        check("gap closed", row["stopping_gap_closed"], fractions[-1])

    mean = report["mean"]
    check("mean gap closed", mean["stopping_gap_closed"], fmean(fractions))
    check("mean wave ceiling", mean["wave_ceiling"], fmean(wave_ceilings))
    check("mean hindsight ceiling", mean["ceiling"], fmean(ceilings))
    check("mean reward", mean["stopping_reward"], fmean(reward(c, stops) for c in curves[TRAIN:]))
    return {
        "training_schedules": len(training),
        "waves": stops,
        "identical_default_logs": len(fractions),
        "held_out_schedules_checked": len(schedules) * len(fractions),
        "fixed_reward": fmean(reward(c, GEOMETRIC) for c in curves[TRAIN:]),
        "stopping_reward": mean["stopping_reward"],
        "wave_ceiling": mean["wave_ceiling"],
        "hindsight_ceiling": mean["ceiling"],
        "mean_gap_closed": mean["stopping_gap_closed"],
    }


if __name__ == "__main__":
    results = {}
    for name, worlds in generate(TRAIN + TEST):
        with TemporaryDirectory() as tmp:
            results[name] = study(Path(tmp), worlds)
    print(
        json.dumps(
            {"seed": SEED, "train": TRAIN, "test": TEST, "tasks": results},
            indent=2,
            allow_nan=False,
        )
    )
