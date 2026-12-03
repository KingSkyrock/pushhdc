"""The steps that every experiment shares, so their results stay comparable.

Evolution scores programs with one set of random hvs, the codebook. A
codebook makes each program look a little better or worse than it is, and
evolution favors the programs that look better. So the finalists get scored
again on new codebooks. With unit ops, the ints of the chosen program then get
tried at other values on the same codebooks (see `pushhdc.choice`). The
program gets reported on other codebooks that played no part in the choice.
Only that report uses the test samples.
"""

import io
import math
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from pushhdc.annealing import anneal
from pushhdc.choice import choose, tune_ints
from pushhdc.encoder_ops import program_text
from pushhdc.evaluation import Evaluator, accuracy_of, centroid_accuracy
from pushhdc.evolution import Result, evolve
from pushhdc.fitness import Fitness, Progress
from pushhdc.inputs import Lookup

CHOICE_CODEBOOKS = range(200, 208)
REPORT_CODEBOOKS = range(100, 105)

# a search gets the spawner, the evaluator of the search, the seed, the
# number of workers and where to tell its progress, and gives back what
# `evolve` and `anneal` give back
type Search = Callable[[Any, Evaluator, int, int, Progress | None], Result]


def _evolve(
    spawner: Any,
    evaluator: Evaluator,
    seed: int,
    workers: int,
    progress: Progress | None,
) -> Result:
    return evolve(
        spawner, evaluator, seed=seed, workers=workers, progress=progress
    )


# `write_report` writes here, at the top of the repo
RESULTS = Path(__file__).parents[1] / "results"


def nyshd_split(count: int) -> tuple[np.ndarray, np.ndarray]:
    """train and test indices. this is the split in NysHD's code (Zhao et
    al., AAAI 2025), so the test samples are the same as theirs."""
    train, test = nyshd_order(count)
    return np.sort(train), np.sort(test)


def nyshd_order(count: int) -> tuple[np.ndarray, np.ndarray]:
    """the train and test indices of `nyshd_split`, in the order that NysHD's
    code holds the samples."""
    # matches scikit-learn's `train_test_split(test_size=0.2, random_state=42)`
    # so `evolve.py` does not need scikit-learn
    shuffled = np.random.RandomState(42).permutation(count)
    test_count = math.ceil(0.2 * count)
    return shuffled[test_count:], shuffled[:test_count]


class Accuracy(NamedTuple):
    """the mean accuracy of an encoder over the report codebooks, in
    cross-validation on train and on test, and on test with the classifier
    that NysHD's code trains when the report asks for it."""

    cross_validated: float
    test: float
    test_retrained: float | None = None


@dataclass(frozen=True)
class Report:
    """the encoder that `evolve_and_report` gives back, with its cost, the
    number of finalists it was chosen from and its accuracy. with unit ops,
    `before_tuning` is the accuracy of the chosen encoder before its ints got
    tuned. with `balanced`, every accuracy in it is balanced accuracy (see
    `Evaluator`). it prints as the lines that the experiments print."""

    program: str
    cost: float
    finalists: int
    accuracy: Accuracy
    before_tuning: Accuracy | None
    balanced: bool = False
    # what a comparison of searches needs and the report does not print. the
    # number of genes of the encoder, and the best fitness of the search
    # after its random start and after each of its steps or generations
    genome_length: int = 0
    history: tuple[Fitness, ...] = ()

    def __str__(self) -> str:
        name = "balanced accuracy" if self.balanced else "accuracy"
        lines = [
            self.program,
            f"cost {self.cost}, chosen from {self.finalists} finalists",
            f"cross-validated {name} {self.accuracy.cross_validated:.3f}",
            f"test {name} {self.accuracy.test:.3f}",
        ]
        if self.accuracy.test_retrained is not None:
            lines.append(
                f"test {name} with NysHD's classifier "
                f"{self.accuracy.test_retrained:.3f}"
            )
        if self.before_tuning is not None:
            before = (
                f"before tuning ints: cross-validated {name} "
                f"{self.before_tuning.cross_validated:.3f}, "
                f"test {name} {self.before_tuning.test:.3f}"
            )
            if self.before_tuning.test_retrained is not None:
                before += (
                    f", with NysHD's classifier "
                    f"{self.before_tuning.test_retrained:.3f}"
                )
            lines.append(before)
        return "\n".join(lines)


def evolve_and_report(
    inputs: Callable[[int], Sequence[np.ndarray | Lookup]],
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    *,
    seed: int,
    unit_ops: bool = False,
    lengths: Sequence[int] | None = None,
    sources: Sequence[Any] | np.ndarray | None = None,
    edges: Sequence[Any] | None = None,
    learning_rate: float | None = None,
    workers: int | None = None,
    balanced_accuracy: bool = False,
    search: Search = _evolve,
    progress: Progress | None = None,
) -> Report:
    """runs the shared protocol on one dataset and gives back what it found.
    it evolves an encoder on codebook `seed`, chooses one of the finalists on
    the choice codebooks and, with `unit_ops`, tunes the ints of that
    finalist on the same codebooks. the report holds the encoder with its
    cross-validated and test accuracy averaged over the report codebooks,
    and with `unit_ops` also the accuracy from before the tuning.

    `inputs(codebook)` makes the inputs of every sample from the hvs of that
    codebook, and each `Evaluator` also gets `unit_ops`, `lengths`, `sources`
    and `edges`. with `learning_rate`, the report also gives the test
    accuracy with the classifier that NysHD's code trains, at that learning
    rate, so the encoder can be compared with NysHD on either classifier.
    scoring runs in `workers` processes, or in one for each CPU. with
    `balanced_accuracy`, evolution, the choice, the tuning and the report all
    use balanced accuracy (see `Evaluator`). `search` is what finds the
    finalists, `evolve` unless it is another search such as `anneal` (see
    `anneal_and_report`). everything after the search is the same. `progress`
    gets the stages of the search and then "choosing", "tuning ints" and
    "reporting", each with 0 parts counted (see `pushhdc.fitness.Progress`).
    """

    def announce(stage: str) -> None:
        if progress is not None:
            progress(stage, 0, 0)

    # the number of a codebook also seeds its folds, because a program can
    # score high on one set of folds by chance, the same as on one codebook
    def evaluator(codebook: int) -> Evaluator:
        return Evaluator(
            inputs(codebook),
            labels,
            train,
            seed=codebook,
            unit_ops=unit_ops,
            lengths=lengths,
            sources=sources,
            edges=edges,
            balanced_accuracy=balanced_accuracy,
        )

    # `choose` and `tune_ints` score on the same new codebooks
    def choice_evaluators() -> Iterator[Evaluator]:
        return (evaluator(codebook) for codebook in CHOICE_CODEBOOKS)

    workers = workers or os.cpu_count() or 1
    search_evaluator = evaluator(seed)
    # tuning tries the same range of ints that new genes get in evolution
    top = search_evaluator.largest_int
    result = search(
        search_evaluator.spawner(), search_evaluator, seed, workers, progress
    )
    # the evaluator of the search can be big, and it is not used again
    del search_evaluator
    announce("choosing")
    chosen, fitness = choose(
        result.finalists, choice_evaluators, workers=workers
    )
    # without unit ops the spawner draws no ints, so there is no range of
    # ints to try
    genome = chosen
    if unit_ops:
        announce("tuning ints")
        genome, fitness = tune_ints(
            chosen, choice_evaluators, top=top, workers=workers
        )

    # tuning can fix ints that evolution got wrong, and so hide a change in
    # how well evolution searches. so the accuracy from before the tuning
    # gets reported too
    announce("reporting")
    reported = _report_accuracies(
        [genome, chosen] if unit_ops else [genome],
        evaluator,
        labels,
        train,
        test,
        learning_rate,
    )
    return Report(
        program=program_text(genome),
        cost=fitness.cost,
        finalists=len(result.finalists),
        accuracy=reported[0],
        before_tuning=reported[1] if unit_ops else None,
        balanced=balanced_accuracy,
        genome_length=len(genome),
        history=tuple(result.history),
    )


def anneal_and_report(
    *args: Any, settings: dict[str, Any] | None = None, **kwargs: Any
) -> Report:
    """`evolve_and_report` with simulated annealing as the search. `settings`
    are the keyword arguments of `anneal` besides the seed and the workers,
    for example `{"chains": 10, "steps": 500}`. every other argument is the
    same as in `evolve_and_report`."""

    def search(
        spawner: Any,
        evaluator: Evaluator,
        seed: int,
        workers: int,
        progress: Progress | None,
    ) -> Result:
        return anneal(
            spawner,
            evaluator,
            seed=seed,
            workers=workers,
            progress=progress,
            **(settings or {}),
        )

    return evolve_and_report(*args, search=search, **kwargs)


def write_report(
    name: str,
    baselines: Callable[[], None],
    evolved: Callable[[], None] | None = None,
    dimension: int | None = None,
) -> None:
    """runs `baselines` and then `evolved`, and writes what they print to
    `results/<name>.txt`. `dimension` is the dimension of the evolved encoder,
    for the line above its report."""
    with redirect_stdout(io.StringIO()) as text:
        baselines()
        if evolved is not None:
            print(f"\nevolved encoder, dimension {dimension}")
            evolved()
    path = RESULTS / f"{name}.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text.getvalue())
    print(f"wrote {path}")


# the mean accuracy of each genome over the report codebooks. each report
# evaluator scores every genome before the next one gets made
def _report_accuracies(
    genomes: list[Any],
    evaluator: Callable[[int], Evaluator],
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    learning_rate: float | None,
) -> list[Accuracy]:
    cross_validated = np.zeros(len(genomes))
    tested = np.zeros(len(genomes))
    retrained = np.zeros(len(genomes))
    for codebook in REPORT_CODEBOOKS:
        report_evaluator = evaluator(codebook)
        # test gets scored the same way as cross-validation
        balanced = report_evaluator.balanced_accuracy
        for i, genome in enumerate(genomes):
            cross_validated[i] += report_evaluator(genome).accuracy
            hvs, _ = report_evaluator.encode(genome)
            assert hvs is not None
            tested[i] += centroid_accuracy(
                hvs, labels, train, test, balanced=balanced
            )
            if learning_rate is not None:
                retrained[i] += retrained_accuracy(
                    hvs,
                    labels,
                    train,
                    test,
                    np.random.default_rng(codebook),
                    learning_rate=learning_rate,
                    balanced=balanced,
                )
    count = len(REPORT_CODEBOOKS)
    return [
        Accuracy(
            float(cross_validated[i] / count),
            float(tested[i] / count),
            None if learning_rate is None else float(retrained[i] / count),
        )
        for i in range(len(genomes))
    ]


def retrained_accuracy(
    hvs: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    rng: np.random.Generator,
    *,
    learning_rate: float,
    epochs: int = 20,
    balanced: bool = False,
) -> float:
    """the test accuracy of the classifier that NysHD's code trains on its
    hvs, as `train` and `test` in their `NysHD_train.py` do it. it starts
    with an hv of zeros for each class and goes over the train samples in a
    new random order on each of `epochs` passes. each sample gets added to its
    own class and taken away from the class it looks most like, each time
    scaled by how unlike that class it is, so the two cancel when the sample
    already looks most like its own class. with `balanced`, it is the
    balanced accuracy of its guesses (see `accuracy_of`)."""
    # their hvs carry a constant scale that `encode` leaves out. each class
    # is a sum of scaled samples, so the scale changes no cosine and no guess
    data = hvs.astype(np.float64)
    classes = np.zeros((int(labels.max()) + 1, data.shape[1]))
    order = np.asarray(train)
    for _ in range(epochs):
        order = order[rng.permutation(len(order))]
        for sample in order:
            similarities = _cosines(data[sample : sample + 1], classes)[0]
            guess = int(np.argmax(similarities))
            label = labels[sample]
            classes[label] += (
                learning_rate * (1 - similarities[label]) * data[sample]
            )
            classes[guess] -= (
                learning_rate * (1 - similarities[guess]) * data[sample]
            )
    guesses = np.argmax(_cosines(data[test], classes), axis=1)
    return accuracy_of(guesses, labels[test], balanced=balanced)


# the cosine of each row of `a` with each row of `b`, which is 0 with a row of
# zeros, as scikit-learn's `cosine_similarity` gives it in their code
def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    def unit(rows: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norms == 0, 1, norms)

    return np.asarray(unit(a) @ unit(b).T)
