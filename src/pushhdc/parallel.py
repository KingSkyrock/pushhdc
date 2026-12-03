"""Scores many genomes at a time, in worker processes when asked."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from multiprocessing import Pool
from typing import Any

from pushhdc.fitness import Evaluate, Fitness

_worker: dict[str, Evaluate] = {}


# runs once as each worker process starts and stores `evaluate` in that
# worker, so that a dataset held inside `evaluate` gets copied to each worker
# one time and not with every genome
def _init_worker(evaluate: Evaluate) -> None:
    _worker["evaluate"] = evaluate


def _evaluate_in_worker(genome: Any) -> Fitness:
    return _worker["evaluate"](genome)


@contextmanager
def scoring(
    evaluate: Evaluate, workers: int
) -> Generator[Callable[[list[Any]], list[Fitness]]]:
    """gives back a function that scores a list of genomes, in worker
    processes when `workers > 1`. results come back in order, which keeps
    parallel runs identical to serial ones. Python has to be able to copy
    `evaluate` to the worker processes, which works for a function or
    object defined at the top level of a module."""
    if workers <= 1:
        yield lambda genomes: [evaluate(genome) for genome in genomes]
        return
    pool = Pool(workers, initializer=_init_worker, initargs=(evaluate,))
    try:
        yield lambda genomes: list(pool.imap(_evaluate_in_worker, genomes))
    except BaseException:
        # an interrupt or an error can leave evaluations running in the
        # workers, which can take minutes each. stop the workers now rather
        # than wait for those evaluations to finish
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
