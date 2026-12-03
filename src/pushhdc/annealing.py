"""Simulated annealing over Push genomes.

It searches the same genomes with the same mutation, scores them with the
same evaluators and gives back the same `Result`, so that the genome it finds
can be compared with the one that evolution finds. Only the way it picks
which genomes to keep differs.
"""

import logging
import math
from typing import Any

import numpy as np

from pushhdc.dedup import deduplicated
from pushhdc.evolution import (
    Result,
    _BestAtEachCost,
    _finalists,
    _rank,
    _simplify,
)
from pushhdc.fitness import (
    Evaluate,
    Fingerprints,
    Fitness,
    Progress,
    Scored,
    ScoredGenome,
)
from pushhdc.parallel import scoring
from pushhdc.pyshgp.gp.genome import Genome
from pushhdc.pyshgp.gp.variation import get_variation_operator

logger = logging.getLogger(__name__)

# the temperature at which a move that is as bad as the average bad move of
# the first round gets accepted half the time
_HALF = math.log(2)

# the temperature of the start when the first round has no bad move to
# measure
_FALLBACK_TEMPERATURE = 0.01


def anneal(
    spawner: Any,
    evaluate: Evaluate,
    *,
    seed: int | None,
    chains: int = 100,
    steps: int = 50,
    initial_genome_size: tuple[int, int] = (10, 50),
    max_genome_length: int = 100,
    cost_weight: float = 0.001,
    initial_temperature: float | None = None,
    final_ratio: float = 0.05,
    accuracy_tolerance: float = 0.01,
    workers: int = 1,
    simplification_steps: int = 200,
    finalist_window: float = 0.02,
    progress: Progress | None = None,
) -> Result:
    """anneals genomes toward higher accuracy and then lower cost, and gives
    back the best genome with the finalists for `choose`.

    `chains` genomes each make `steps` moves. a move mutates the genome of
    the chain with the mutation that `evolve` uses, and the chain takes the
    new genome when its energy is not higher. the energy of a genome is
    `1 - accuracy + cost_weight * cost`. when the energy is higher by `d`,
    the chain takes it with probability `exp(-d / temperature)` and
    otherwise keeps its genome. so a high temperature lets chains walk
    through worse genomes, and a low one makes them keep what they have.

    the temperature falls from `initial_temperature` to `final_ratio` times
    that over the steps, by the same factor at each step, and both have to
    be above 0. with no `initial_temperature`, the start is set from the
    first step: it is the
    temperature at which a move that is as bad as the average bad move of
    that step gets taken half the time. the chains go step by step together,
    so the genomes of one step score in one batch, in `workers` processes
    when `workers > 1`. a run scores `chains * (steps + 1)` genomes, the
    random ones at the start and `chains` new ones at each step, not
    counting the repeats that a `fingerprint` saves and the genomes that
    simplification scores.

    the best genome has the highest accuracy, then the lowest cost, and
    genomes within `accuracy_tolerance` of the best accuracy of the run
    count as tied, as in `evolve`. `history` holds the best fitness after
    the random genomes and after each step. `finalists` and the final
    simplification of the best genome are the same as in `evolve`. when
    `evaluate` has a `fingerprint` method, genomes that share a fingerprint
    get scored once (see `pushhdc.dedup`).

    `progress`, when given, gets called with "annealing" and the number of
    steps done out of `steps` before the first step and after each one, and
    then with "simplifying" before the final simplification.
    """
    if initial_temperature is not None and initial_temperature <= 0:
        raise ValueError("`initial_temperature` has to be above 0")
    if final_ratio <= 0:
        raise ValueError("`final_ratio` has to be above 0")
    rng = np.random.default_rng(seed)

    def report(stage: str, done: int = 0, total: int = 0) -> None:
        if progress is not None:
            progress(stage, done, total)

    umad = get_variation_operator("umad")

    def energy(fitness: Fitness) -> float:
        return 1 - fitness.accuracy + cost_weight * fitness.cost

    def mutated(genome: Any) -> Any:
        child = umad.produce([genome], spawner, rng=rng)
        return Genome(child[:max_genome_length])

    genomes = [
        spawner.spawn_genome(initial_genome_size, rng=rng)
        for _ in range(chains)
    ]
    archive = _BestAtEachCost()
    best_accuracy = 0.0

    with scoring(evaluate, workers) as score_in_full:
        score = (
            deduplicated(score_in_full, evaluate.fingerprint)
            if isinstance(evaluate, Fingerprints)
            else score_in_full
        )

        def scored(genomes: list[Any]) -> Scored:
            return [
                ScoredGenome(genome, fitness)
                for genome, fitness in zip(genomes, score(genomes), strict=True)
            ]

        # the best genome of the run so far, and the best accuracy that it
        # counts its tolerance from
        def record(batch: Scored) -> ScoredGenome:
            nonlocal best_accuracy
            best_accuracy = max(
                best_accuracy, *(pair.fitness.accuracy for pair in batch)
            )
            archive.add(batch)
            return _rank(list(archive), best_accuracy - accuracy_tolerance)[0]

        report("annealing", 0, steps)
        current = scored(genomes)
        history = [record(current).fitness]
        start = initial_temperature
        for step in range(steps):
            proposals = scored([mutated(pair.genome) for pair in current])
            changes = [
                energy(new.fitness) - energy(old.fitness)
                for old, new in zip(current, proposals, strict=True)
            ]
            if start is None:
                start = _calibrated(changes)
            temperature = _cooled(start, final_ratio, step, steps)
            takes = [_taken(change, temperature, rng) for change in changes]
            current = [
                new if take else old
                for old, new, take in zip(
                    current, proposals, takes, strict=True
                )
            ]
            logger.info(
                "step %d: temperature %.5f, %.0f%% of moves taken, %.0f%% "
                "of moves made a genome worse",
                step,
                temperature,
                100 * sum(takes) / chains,
                100 * sum(change > 0 for change in changes) / chains,
            )
            history.append(record(proposals).fitness)
            report("annealing", step + 1, steps)

        report("simplifying")

        # a deletion that keeps the fingerprint gets the saved accuracy and
        # skips the full run
        def simplify(pair: ScoredGenome) -> ScoredGenome:
            return _simplify(
                pair,
                lambda genome: score([genome])[0],
                simplification_steps,
                rng,
            )

        best = simplify(
            _rank(list(archive), best_accuracy - accuracy_tolerance)[0]
        )
        # a shared fingerprint only shows that two genomes encode the probe
        # samples the same way, so the genome that comes back gets a full run
        # for its true score
        if score is not score_in_full:
            [fitness] = score_in_full([best.genome])
            best = ScoredGenome(best.genome, fitness)
        finalists = _finalists(
            archive, best_accuracy - finalist_window, simplify
        )
    return Result(best.genome, best.fitness, history, finalists)


# the temperature at which the average of the moves that made a genome worse
# gets taken half the time. when no move made a genome worse, there is
# nothing to measure
def _calibrated(changes: list[float]) -> float:
    worse = [change for change in changes if change > 0]
    if not worse:
        return _FALLBACK_TEMPERATURE
    return float(np.mean(worse)) / _HALF


# the temperature at `step` of `steps`, falling from `start` to `start *
# final_ratio` by the same factor at each step
def _cooled(start: float, final_ratio: float, step: int, steps: int) -> float:
    return float(start * final_ratio ** (step / max(steps - 1, 1)))


# whether a chain takes a move that changes its energy by `change`. a move
# that does not raise the energy is always taken
def _taken(change: float, temperature: float, rng: np.random.Generator) -> bool:
    if change <= 0:
        return True
    return bool(rng.random() < math.exp(-change / temperature))
