"""Tests for scoring many genomes at a time in worker processes."""

import threading
import time

import pytest

from pushhdc.fitness import Fitness
from pushhdc.parallel import scoring

# Helpers


# makes genome 0 finish last in parallel. the "genomes" are plain ints
def slow_first(genome: int) -> Fitness:
    if genome == 0:
        time.sleep(0.3)
    return Fitness(accuracy=genome, cost=0)


# takes far longer than any test waits, so a test that gets past it has
# stopped the worker instead of waiting for it
def very_slow(genome: int) -> Fitness:
    time.sleep(120)
    return Fitness(accuracy=genome, cost=0)


# starts two slow evaluations, then is interrupted while they run. it records
# the time of the interrupt in `interrupted_at`
def interrupted_while_busy(interrupted_at: list[float]) -> None:
    with scoring(very_slow, workers=2) as evaluate_all:
        # the call blocks in the workers, so it runs in a thread
        threading.Thread(
            target=evaluate_all, args=([1, 2],), daemon=True
        ).start()
        time.sleep(1.0)
        interrupted_at.append(time.perf_counter())
        raise KeyboardInterrupt


# Tests


def test_parallel_scores_line_up_with_their_genomes() -> None:
    """parallel evaluation returns each score in its genome's position.

    genome 0 is slow, so it finishes after the others. fails if results are
    taken in the order workers finish (`imap_unordered`), which pairs
    genomes with the wrong scores.
    """
    genomes = list(range(6))
    with scoring(slow_first, workers=2) as evaluate_all:
        assert evaluate_all(genomes) == [Fitness(g, 0) for g in genomes]


def test_an_interrupt_stops_the_workers_without_waiting_for_them() -> None:
    """an interrupt while workers are busy stops them at once, instead of
    waiting for their evaluations to finish.

    fails if cleanup waits for running evaluations (`close` and `join`
    alone), which here would take about two minutes.
    """
    interrupted_at: list[float] = []
    with pytest.raises(KeyboardInterrupt):
        interrupted_while_busy(interrupted_at)
    assert time.perf_counter() - interrupted_at[0] < 30
