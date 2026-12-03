"""Tests for the annealing loop, using toy evaluators instead of HDC."""

import itertools
import math
from typing import Any

import numpy as np
import pytest

from pushhdc.annealing import _calibrated, _cooled, _taken, anneal
from pushhdc.evolution import Result
from pushhdc.fitness import Evaluate, Fitness, Probe, Progress
from pushhdc.pyshgp.gp.genome import GeneSpawner
from pushhdc.pyshgp.push.atoms import InstructionMeta
from pushhdc.pyshgp.push.instruction_set import InstructionSet

CHAINS = 10
STEPS = 6

# Helpers


# stands in for an hdc evaluator with something cheap and deterministic.
# "accuracy" is the share of genes that are instructions
def instruction_share(genome: Any) -> float:
    instructions = sum(isinstance(gene, InstructionMeta) for gene in genome)
    return instructions / max(len(genome), 1)


def toy_fitness(genome: Any) -> Fitness:
    return Fitness(accuracy=instruction_share(genome), cost=len(genome))


def accuracy_only(genome: Any) -> Fitness:
    return Fitness(accuracy=instruction_share(genome), cost=0)


# remembers each genome's length and fitness, to look at everything the loop
# scored. only works in a single process
class Recorder:
    def __init__(self, evaluate: Evaluate) -> None:
        self.evaluate = evaluate
        self.seen: list[tuple[int, Fitness]] = []

    def __call__(self, genome: Any) -> Fitness:
        fitness = self.evaluate(genome)
        self.seen.append((len(genome), fitness))
        return fitness


# scores like `toy_fitness` and counts the genomes it really scores. every
# genome gets the same fingerprint, so only the first one needs scoring
class OneFingerprint:
    def __init__(self) -> None:
        self.scored = 0

    def __call__(self, genome: Any) -> Fitness:
        self.scored += 1
        return toy_fitness(genome)

    def fingerprint(self, genome: Any) -> Probe:
        return Probe(b"same", len(genome))


# every genome scores worse than all the ones before it
class WorseEachTime:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, genome: Any) -> Fitness:
        self.calls += 1
        return Fitness(accuracy=1 / self.calls, cost=0)


# a small seeded run. each test passes only the settings it checks.
# simplification is off unless a test turns it on, since it could shrink a
# wrongly picked best genome and hide a ranking bug
def run(
    evaluate: Evaluate,
    *,
    workers: int = 1,
    max_genome_length: int = 100,
    accuracy_tolerance: float = 0.0,
    simplification_steps: int = 0,
    finalist_window: float = 0.02,
    initial_temperature: float | None = None,
    final_ratio: float = 0.05,
    progress: Progress | None = None,
) -> Result:
    spawner = GeneSpawner(
        n_inputs=1,
        instruction_set=InstructionSet().register_core_by_stack({"int"}),
        literals=[1, 2],
        erc_generators=[],
    )
    return anneal(
        spawner,
        evaluate,
        seed=0,
        chains=CHAINS,
        steps=STEPS,
        initial_genome_size=(5, 15),
        max_genome_length=max_genome_length,
        accuracy_tolerance=accuracy_tolerance,
        workers=workers,
        simplification_steps=simplification_steps,
        finalist_window=finalist_window,
        initial_temperature=initial_temperature,
        final_ratio=final_ratio,
        progress=progress,
    )


# Tests


def test_progress_counts_each_step_and_then_announces_simplifying() -> None:
    """`progress` hears the steps done out of all of them, from 0 to the
    last, and then that simplification has started.

    fails if a step goes unreported, which leaves a progress bar stuck, or if
    `progress` changes the result of the run.
    """
    calls: list[tuple[str, int, int]] = []

    def progress(stage: str, done: int, total: int) -> None:
        calls.append((stage, done, total))

    result = run(toy_fitness, progress=progress)
    assert calls == [
        *[("annealing", done, STEPS) for done in range(STEPS + 1)],
        ("simplifying", 0, 0),
    ]
    assert result == run(toy_fitness)


def test_same_seed_gives_same_run_serial_and_parallel() -> None:
    """a seeded run gives the same result in one process or several.

    fails if the seed does not drive every random choice, or if parallel
    evaluation scores genomes differently from serial.
    """
    assert run(toy_fitness) == run(toy_fitness, workers=2)


def test_a_run_scores_chains_times_steps_plus_one_genomes() -> None:
    """the random start and each step score one genome for each chain.

    fails if a step scores more or fewer genomes, which breaks the budget
    that a comparison with `evolve` relies on.
    """
    recorder = Recorder(toy_fitness)
    run(recorder)
    assert len(recorder.seen) == CHAINS * (STEPS + 1)


def test_history_has_the_start_and_each_step_and_never_gets_worse() -> None:
    """`history` holds the best fitness after the start and after each step,
    and the best of a run only improves.

    every genome scores worse than the ones before it, so the best has to
    stay the one from the start. fails if `history` has the wrong length, or
    if the best can be lost.
    """
    history = run(WorseEachTime()).history
    assert len(history) == STEPS + 1
    assert all(fitness == history[0] for fitness in history)

    history = run(toy_fitness).history
    keys = [(-fitness.accuracy, fitness.cost) for fitness in history]
    assert keys == sorted(keys, reverse=True)


def test_best_genome_has_the_highest_accuracy_then_the_lowest_cost() -> None:
    """the best genome is the most accurate one that the run scored, and
    among equally accurate genomes the cheapest.

    fails if the best genome is the last one that chains held instead of the
    best one that the run saw, or if cost is ignored in a tie.
    """
    by_accuracy = Recorder(accuracy_only)
    best = run(by_accuracy).best_fitness
    assert best.accuracy == max(f.accuracy for _, f in by_accuracy.seen)

    by_both = Recorder(toy_fitness)
    best = run(by_both).best_fitness
    top = max(f.accuracy for _, f in by_both.seen)
    assert best == min(
        (f for _, f in by_both.seen if f.accuracy == top),
        key=lambda f: f.cost,
    )


def test_no_genome_is_longer_than_the_max() -> None:
    """every genome that a step makes fits `max_genome_length`.

    fails if mutated genomes are not cut to length, which lets genomes grow
    without bound.
    """
    recorder = Recorder(toy_fitness)
    run(recorder, max_genome_length=15)
    assert max(length for length, _ in recorder.seen[CHAINS:]) <= 15


def test_a_move_that_does_not_raise_energy_is_always_taken() -> None:
    """`_taken` takes every move that keeps or lowers the energy, at any
    temperature.

    fails if equal moves are refused, which stops chains from crossing
    plateaus.
    """
    rng = np.random.default_rng(0)
    for temperature in (1e-9, 0.1, 100.0):
        assert _taken(0.0, temperature, rng)
        assert _taken(-0.5, temperature, rng)


def test_a_worse_move_is_taken_more_often_when_it_is_hotter() -> None:
    """the share of worse moves that get taken follows `exp(-d / T)`.

    fails if the acceptance probability is wrong, for example by using the
    temperature the other way round.
    """
    rng = np.random.default_rng(0)
    trials = 20_000

    def share(temperature: float) -> float:
        return (
            sum(_taken(0.1, temperature, rng) for _ in range(trials)) / trials
        )

    assert abs(share(0.1) - math.exp(-1)) < 0.02
    assert share(10.0) > share(0.1) > share(0.01)


def test_the_start_temperature_changes_the_run() -> None:
    """a run that starts very cold and one that starts very hot differ.

    fails if `initial_temperature` does nothing.
    """
    assert run(toy_fitness, initial_temperature=1e-9) != run(
        toy_fitness, initial_temperature=1e9
    )


def test_temperatures_have_to_be_above_zero() -> None:
    """a start temperature or final ratio of 0 or less is refused.

    fails if one gets through, which would divide by a temperature of 0 when
    a worse move comes up.
    """
    with pytest.raises(ValueError, match="initial_temperature"):
        run(toy_fitness, initial_temperature=0.0)
    with pytest.raises(ValueError, match="final_ratio"):
        run(toy_fitness, final_ratio=0.0)


def test_calibrated_temperature_takes_the_average_bad_move_half_the_time() -> (
    None
):
    """the start temperature `T` makes `exp(-mean_bad / T)` one half, and the
    moves that did not make a genome worse do not count.

    fails if good moves count in the average, or if a step without a bad
    move has no temperature to start from.
    """
    mean_bad = (0.1 + 0.3) / 2
    temperature = _calibrated([0.1, -1.0, 0.3, 0.0])
    assert math.isclose(math.exp(-mean_bad / temperature), 0.5)
    assert _calibrated([-1.0, 0.0]) > 0


def test_cooling_runs_from_the_start_to_the_final_ratio() -> None:
    """the first step is at the start temperature, the last is at
    `final_ratio` times it, and each step is colder by the same factor.

    fails if the schedule is off by a step or does not end at the ratio.
    """
    temperatures = [_cooled(2.0, 0.05, step, 11) for step in range(11)]
    assert temperatures[0] == 2.0
    assert math.isclose(temperatures[-1], 0.1)
    factors = [b / a for a, b in itertools.pairwise(temperatures)]
    assert all(math.isclose(factor, factors[0]) for factor in factors)
    assert _cooled(2.0, 0.05, 0, 1) == 2.0


def test_finalists_are_close_to_the_best() -> None:
    """every finalist is within `finalist_window` of the most accurate genome
    the run has seen, and there are some.

    fails if the window is ignored, which gives `choose` genomes that cannot
    win and wastes its evaluations.
    """
    recorder = Recorder(toy_fitness)
    finalists = run(recorder, finalist_window=0.02).finalists
    most_accurate = max(f.accuracy for _, f in recorder.seen)
    assert finalists
    assert all(f.accuracy >= most_accurate - 0.02 for _, f in finalists)


def test_anneal_returns_a_simplified_genome_and_finalists() -> None:
    """the best genome and the finalists come back without the genes that do
    not help.

    genes cost nothing, so annealing alone leaves genomes long, and only
    simplification shrinks them to one gene. fails if `anneal` skips
    simplification or returns the genomes from before it.
    """
    result = run(accuracy_only, simplification_steps=200)
    assert len(result.best_genome) == 1
    assert all(len(genome) == 1 for genome, _ in result.finalists)


def test_anneal_scores_each_fingerprint_once() -> None:
    """with an evaluator that has a `fingerprint`, only one genome per
    fingerprint gets scored, plus one full run of the genome that comes back.

    fails if `anneal` ignores the fingerprint and scores every genome, or if
    the score it returns is a saved one instead of one from a full run.
    """
    evaluator = OneFingerprint()
    result = run(evaluator)
    assert evaluator.scored == 2
    assert result.best_fitness == toy_fitness(result.best_genome)
