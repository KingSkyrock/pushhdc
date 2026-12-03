"""Compares evolution and simulated annealing on UCI HAR, on the same
problem, budget and protocol.

There are two methods: `evolution` (`evolve`) and `annealing` (`anneal`).
each run goes through the whole shared protocol (see `experiments.protocol`) and gets appended as one line to
`results/har_annealing_runs.jsonl`, so an interrupted comparison picks up
where it stopped. the sweep picks settings on cross-validated accuracy only.

    uv run python -m experiments.human_activity_recognition.compare pilot
    uv run python -m experiments.human_activity_recognition.compare sweep
    uv run python -m experiments.human_activity_recognition.compare main \
        --seeds 0 1 2 --settings '{"chains": 100, "steps": 50}'
    uv run python -m experiments.human_activity_recognition.compare summarize
"""

import argparse
import json
import logging
import statistics
import time
from typing import Any

import numpy as np

from experiments.human_activity_recognition.common import SEED, problem
from experiments.progress import RunBar
from experiments.protocol import (
    RESULTS,
    Report,
    anneal_and_report,
    evolve_and_report,
)
from pushhdc.annealing import anneal
from pushhdc.evaluation import Evaluator
from pushhdc.fitness import Progress

METHODS = ("evolution", "annealing")
RUNS = RESULTS / "har_annealing_runs.jsonl"
SUMMARY = RESULTS / "human_activity_recognition_annealing.txt"

# the settings of `anneal` that the headline comparison starts from
DEFAULT_SETTINGS: dict[str, Any] = {
    "chains": 100,
    "steps": 50,
    "cost_weight": 0.001,
    "final_ratio": 0.05,
}

# the sweep changes one setting at a time from the defaults. every chain
# shape gets the same 5000 genomes, as the defaults do
SWEEP: dict[str, dict[str, Any]] = {
    "base": {},
    "shape-25x200": {"chains": 25, "steps": 200},
    "shape-10x500": {"chains": 10, "steps": 500},
    "cost-0": {"cost_weight": 0.0},
    "cost-0.01": {"cost_weight": 0.01},
    "final-0.2": {"final_ratio": 0.2},
    # the pilot's calibrated start is hot, so a colder end is worth a run
    "final-0.01": {"final_ratio": 0.01},
}


def run_one(
    problem_arguments: dict[str, Any],
    method: str,
    seed: int,
    label: str,
    settings: dict[str, Any],
    progress: Progress | None = None,
) -> dict[str, Any]:
    """runs the protocol once with `method` and gives back its record.
    `progress` hears how far the run has come."""
    start = time.perf_counter()
    if method == "evolution":
        report = evolve_and_report(
            **problem_arguments, seed=seed, progress=progress
        )
        used: dict[str, Any] = {}
    else:
        used = {**DEFAULT_SETTINGS, **settings}
        report = anneal_and_report(
            **problem_arguments, seed=seed, settings=used, progress=progress
        )
    return _record(
        report, method, seed, label, used, time.perf_counter() - start
    )


def _record(
    report: Report,
    method: str,
    seed: int,
    label: str,
    settings: dict[str, Any],
    seconds: float,
) -> dict[str, Any]:
    before = report.before_tuning
    return {
        "label": label,
        "method": method,
        "seed": seed,
        "settings": settings,
        "seconds": seconds,
        "cost": report.cost,
        "finalists": report.finalists,
        "genome_length": report.genome_length,
        "cv": report.accuracy.cross_validated,
        "test": report.accuracy.test,
        "cv_before_tuning": None if before is None else before.cross_validated,
        "test_before_tuning": None if before is None else before.test,
        "history": [f.accuracy for f in report.history],
        "program": report.program,
    }


def _done() -> set[tuple[str, str, int]]:
    if not RUNS.exists():
        return set()
    records = (json.loads(line) for line in RUNS.read_text().splitlines())
    return {(r["label"], r["method"], r["seed"]) for r in records}


def _append(record: dict[str, Any]) -> None:
    RUNS.parent.mkdir(exist_ok=True)
    with RUNS.open("a") as file:
        file.write(json.dumps(record) + "\n")


def _run_all(
    plan: list[tuple[str, str, int, dict[str, Any]]],
) -> None:
    """runs each (label, method, seed, settings) of `plan` that has no
    record yet."""
    done = _done()
    todo = []
    for run in plan:
        if run[:3] in done:
            print(f"skipping {run[0]} {run[1]} seed {run[2]}: already done")
        else:
            todo.append(run)
    if not todo:
        return
    problem_arguments = problem()
    progress = RunBar(len(todo))
    try:
        for label, method, seed, settings in todo:
            progress.start(f"{label} {method} seed {seed}")
            record = run_one(
                problem_arguments, method, seed, label, settings, progress
            )
            _append(record)
            progress.finish(
                f"{label} {method} seed {seed}: "
                f"cv {record['cv']:.3f} test {record['test']:.3f} "
                f"cost {record['cost']} in {record['seconds'] / 60:.1f} min"
            )
    finally:
        progress.close()


def summary(label: str) -> str:
    """a table of the runs with `label`, by method, with the mean and the
    standard deviation of each measure over seeds and the value of each
    seed."""
    if not RUNS.exists():
        return "no runs yet"
    records = [
        r
        for r in map(json.loads, RUNS.read_text().splitlines())
        if r["label"] == label
    ]
    measures = [
        ("cv", "cross-validated accuracy"),
        ("test", "test accuracy"),
        ("cv_before_tuning", "cv accuracy before tuning ints"),
        ("test_before_tuning", "test accuracy before tuning ints"),
        ("cost", "cost"),
        ("genome_length", "genes in the encoder"),
        ("finalists", "finalists"),
        ("seconds", "seconds"),
    ]
    lines = [f"label {label}"]
    for method in METHODS:
        mine = sorted(
            (r for r in records if r["method"] == method),
            key=lambda r: r["seed"],
        )
        if not mine:
            continue
        lines.append(f"\n{method}, seeds {[r['seed'] for r in mine]}")
        for key, name in measures:
            values = [r[key] for r in mine if r[key] is not None]
            if not values:
                continue
            spread = statistics.pstdev(values) if len(values) > 1 else 0.0
            lines.append(
                f"  {name}: mean {statistics.mean(values):.4f} "
                f"std {spread:.4f}, per seed "
                f"{[round(v, 4) for v in values]}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="times one small annealing run")
    sweep = commands.add_parser("sweep", help="one-at-a-time settings sweep")
    sweep.add_argument("--seed", type=int, default=SEED)
    main_run = commands.add_parser("main", help="the headline comparison")
    main_run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main_run.add_argument(
        "--methods", nargs="+", choices=METHODS, default=METHODS
    )
    main_run.add_argument("--settings", type=json.loads, default={})
    main_run.add_argument("--label", default="main")
    report = commands.add_parser("summarize", help="the table of a label")
    report.add_argument("--label", default="main")
    arguments = parser.parse_args()

    if arguments.command == "pilot":
        _pilot()
    elif arguments.command == "sweep":
        _run_all(
            [
                (f"sweep-{name}", "annealing", arguments.seed, settings)
                for name, settings in SWEEP.items()
            ]
        )
        for name in SWEEP:
            print(summary(f"sweep-{name}"))
    elif arguments.command == "main":
        _run_all(
            [
                (arguments.label, method, seed, arguments.settings)
                for seed in arguments.seeds
                for method in arguments.methods
            ]
        )
        text = summary(arguments.label)
        print(text)
        SUMMARY.parent.mkdir(exist_ok=True)
        SUMMARY.write_text(text + "\n")
        print(f"wrote {SUMMARY}")
    else:
        print(summary(arguments.label))


def _pilot() -> None:
    """times the evaluator of the search on a few genomes and runs a tiny
    annealing, to estimate the time of a full run and check how many moves
    the calibrated temperature takes."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments = problem()
    evaluator = Evaluator(
        arguments["inputs"](SEED),
        arguments["labels"],
        arguments["train"],
        seed=SEED,
        unit_ops=True,
        sources=arguments["sources"],
    )
    spawner = evaluator.spawner()
    rng = np.random.default_rng(0)
    genomes = [spawner.spawn_genome((10, 50), rng=rng) for _ in range(10)]
    start = time.perf_counter()
    for genome in genomes:
        evaluator(genome)
    per_genome = (time.perf_counter() - start) / len(genomes)
    print(f"{per_genome:.2f} s per random genome, serial")
    print(
        f"about {5100 * per_genome / 3 / 3600:.1f} hours for 5100 genomes on "
        f"3 workers, before dedup savings"
    )
    start = time.perf_counter()
    result = anneal(spawner, evaluator, seed=0, chains=6, steps=5, workers=3)
    print(
        f"tiny anneal, 6 chains x 5 steps: {time.perf_counter() - start:.0f} s"
    )
    print("history of best accuracy:", [f.accuracy for f in result.history])


if __name__ == "__main__":
    main()
