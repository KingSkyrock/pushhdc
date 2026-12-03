"""NysHD, the encoder the string and graph experiments compare against.

NysHD (Zhao et al., AAAI 2025) turns a similarity between samples, called a
kernel, into an hv by comparing each sample with training samples, called
landmarks. The projection uses how the landmarks compare with each other, so
dot products between hvs follow the kernel. Its string kernel is the gappy
pair kernel. This runs NysHD's own code for that kernel with no changes, from
a clone of their code in `nyshd/` at the top of this repo. Their code is at
https://github.com/QuanlingZhao/AAAI-25-Bridging-the-Gap-Between-HDC-and-Kernel-Methods-via-the-Nystrom-Method

Its graph kernel is the propagation kernel of the grakel package, in the form
for labels on the nodes or the form for numbers on the nodes. The graph
baselines in `experiments.graphs.baselines` call it the way their code does
and make hvs from it with `encode` and `with_chosen_setting` from here.

We wrote the code that makes hvs from these kernels and picks their setting.
`encode` does what `encode` in their `NysHD_train.py` does, without its
constant scale, which changes no cosine. The hvs then go to the same
nearest-centroid classifier as every other encoder here, and
`retrained_accuracy` in `experiments.protocol` gives their accuracy with the
classifier that their code trains as well.

Their code uses one kernel setting for each dataset. Here NysHD tries the
settings near theirs and keeps the one with the best accuracy in
cross-validation on train, so a person does not choose its kernel, the same as
for evolution.
"""

import ast
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack

from pushhdc.evaluation import accuracy_of, centroid_guesses

type KernelFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]
# (k, g, apart). the gappy pair kernel counts pairs of k-mers up to g letters
# apart, or k-mers alone when g is 0. with `apart`, a pair at one gap size is
# a different feature from the same pair at another gap size
type Setting = tuple[int, int, bool]
# a function that takes a dimension and a random generator, and gives the
# NysHD hvs of every sample
type Encoder = Callable[[int, np.random.Generator], np.ndarray]

CODE = (
    Path(__file__).parents[1]
    / "nyshd"
    / "Framework"
    / "NysHD"
    / "gen_kernel_matrix.py"
)
# their code makes a dense row for each sequence, so the features get made a
# few sequences at a time, with about this many numbers in each part
PART = 25_000_000


def settings(longest_k: int) -> list[Setting]:
    """the settings NysHD can pick from, with k-mers up to `longest_k`."""
    return [(k, 0, False) for k in range(1, longest_k + 1)] + [
        (k, g, apart)
        for k in range(1, longest_k + 1)
        for g in (1, 2, 3)
        for apart in (False, True)
    ]


def kernels(
    strings: list[str], alphabet: int, menu: list[Setting]
) -> dict[Setting, KernelFunction]:
    """NysHD's kernel for each setting on the menu, over sample numbers.
    `alphabet` is the `t` of their code, 0 for DNA, 2 for proteins and 3 for
    text."""
    space = _their_code()
    letters = len(space["alphabets"][alphabet])
    out: dict[Setting, KernelFunction] = {}
    for k, g, apart in menu:
        width = letters ** (2 * k if g else k) * (g + 1 if g and apart else 1)
        size = max(1, PART // width)
        features = vstack(
            [
                space["gappypair_kernel"](
                    strings[start : start + size],
                    k=k,
                    g=g,
                    t=alphabet,
                    # `include_flanking` and `sparse` are set as their code
                    # sets them for every string dataset
                    include_flanking=True,
                    gapDifferent=apart,
                    sparse=True,
                )
                for start in range(0, len(strings), size)
            ]
        ).tocsr()

        def kernel(
            a: np.ndarray, b: np.ndarray, features: Any = features
        ) -> np.ndarray:
            return np.asarray((features[a] @ features[b].T).toarray())

        out[k, g, apart] = kernel
    return out


def encode(
    kernel: KernelFunction,
    pool: np.ndarray,
    batches: Sequence[np.ndarray],
    dimension: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """the NysHD hvs of the samples of each of `batches` in turn, with
    landmarks from `pool`. their code compares the landmarks with train and
    then with test, one call each, and a kernel can give a sample other
    values when other samples share its call, so each batch gets its own
    call here too."""
    # the number of landmarks that NysHD's code takes from train
    count = min(max(int(len(pool) * 0.02), 300), len(pool))
    landmarks = rng.choice(pool, size=count, replace=False)
    values, vectors = np.linalg.eigh(kernel(landmarks, landmarks))
    values[values <= 0] = 1e-15
    projection = rng.uniform(-1, 1, size=(dimension, len(landmarks)))
    projection /= np.linalg.norm(projection, axis=1, keepdims=True)
    encoding = projection @ np.diag(values**-0.5) @ vectors.T
    compared = np.concatenate([kernel(rows, landmarks) for rows in batches])
    return np.sign(compared @ encoding.T)


def encode_split(
    kernel: KernelFunction,
    train: np.ndarray,
    test: np.ndarray,
    dimension: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """the NysHD hvs of every sample, in the order of the sample numbers,
    with landmarks from `train`. `train` and `test` hold every sample between
    them, and they go to the kernel as their code sends train and test, train
    first and each in its own order."""
    hvs = encode(kernel, train, [train, test], dimension, rng)
    out = np.empty_like(hvs)
    out[np.concatenate([train, test])] = hvs
    return out


def cross_validated(
    kernel: KernelFunction,
    labels: np.ndarray,
    train: np.ndarray,
    dimension: int,
    *,
    balanced: bool = False,
) -> float:
    """mean accuracy over folds of `train`, with landmarks from the other
    folds. each fold uses the same seed for every kernel, so the kernels get
    the same landmarks and projection. with `balanced`, it is the balanced
    accuracy of the guesses of all folds together, as `Evaluator` scores
    it."""
    order = np.random.RandomState(0).permutation(len(train))
    guesses, truths = [], []
    for fold, held_out in enumerate(np.array_split(order, 5)):
        inner = np.setdiff1d(order, held_out)
        rng = np.random.default_rng(100 + fold)
        # the held-out samples go to the kernel in a call of their own, as
        # test does in their code
        rows = train[np.concatenate([inner, held_out])]
        hvs = encode(
            kernel,
            train[inner],
            [train[inner], train[held_out]],
            dimension,
            rng,
        )
        seen = np.arange(len(inner))
        guesses.append(
            centroid_guesses(
                hvs, labels[rows], seen, np.arange(len(inner), len(rows))
            )
        )
        truths.append(labels[train[held_out]])
    if balanced:
        return accuracy_of(
            np.concatenate(guesses), np.concatenate(truths), balanced=True
        )
    accuracies = [
        accuracy_of(g, t) for g, t in zip(guesses, truths, strict=True)
    ]
    return float(np.mean(accuracies))


def with_chosen_setting[S](
    kernels: dict[S, KernelFunction],
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray | None = None,
    *,
    balanced: bool = False,
) -> tuple[Encoder, Callable[[int], S]]:
    """the NysHD encoder, and the kernel setting that it uses at each
    dimension. the setting is the one with the best accuracy in
    cross-validation on `train`, or the best balanced accuracy with
    `balanced`. the encoder makes hvs as `encode_split` does, and `test` is
    every sample not in `train` unless it is given."""
    if test is None:
        test = np.setdiff1d(np.arange(len(labels)), train)

    @cache
    def setting(dimension: int) -> S:
        return max(
            kernels,
            key=lambda s: cross_validated(
                kernels[s], labels, train, dimension, balanced=balanced
            ),
        )

    def encoder(dimension: int, rng: np.random.Generator) -> np.ndarray:
        kernel = kernels[setting(dimension)]
        return encode_split(kernel, train, test, dimension, rng)

    return encoder, setting


# their file also loads data for their other experiments, which needs
# packages we do not use, so only its settings and functions run
@cache
def _their_code() -> dict[str, Any]:
    tree = ast.parse(CODE.read_text())
    keep = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        or (
            isinstance(node, ast.FunctionDef)
            and node.name != "gen_kernel_matrix"
        )
    ]
    space: dict[str, Any] = {"np": np, "csr_matrix": csr_matrix}
    exec(compile(ast.Module(keep, type_ignores=[]), CODE, "exec"), space)
    return space
