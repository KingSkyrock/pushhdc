"""Baselines for NysHD's datasets of graphs.

Run with `uv run --with grakel python -m experiments.graphs.baselines mutag`,
or `nci1`, `enzymes`, `bzr` or `cox2` in place of `mutag`. The NysHD rows
need grakel, which has the graph kernels that NysHD's code uses. On the
datasets in `BALANCED`, every row gives balanced accuracy, and NysHD picks its
setting by balanced accuracy too.
"""

import sys
import zlib
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import Any

import grakel.kernels  # type: ignore[import-untyped]
import numpy as np

from experiments import nyshd
from experiments.graphs.datasets import (
    BALANCED,
    LEARNING_RATE,
    Graphs,
    load,
    node_levels,
    number_hvs,
)
from experiments.protocol import nyshd_order, retrained_accuracy
from pushhdc.evaluation import accuracy_of, centroid_accuracy

# a function that takes the hvs of every sample and a random generator, and
# gives the test accuracy of a classifier trained on them
type Classifier = Callable[[np.ndarray, np.random.Generator], float]

DIMENSIONS = (64, 256, 1024, 4096, 10000)
SEEDS = range(5)
# NysHD's code sets `t_max` by hand for each dataset, and the values it uses
# for all its datasets lie from 1 to 10
T_MAXES = list(range(1, 11))
THEIR_T_MAX = {"mutag": 10, "nci1": 5, "enzymes": 1, "bzr": 1, "cox2": 5}


# one hv of -1s and 1s for each node label
def label_hvs(
    graphs: Graphs, dimension: int, rng: np.random.Generator
) -> np.ndarray:
    count = max(int(nodes.max()) for nodes in graphs.nodes) + 1
    return rng.choice(np.array([-1, 1], dtype=np.int8), (count, dimension))


# the hv of each node, one array shaped (nodes, dimension) for each graph in
# turn. it is the hv of the node's label, or with numbers on the nodes, the
# sum of the level hvs of its numbers, from the same level hvs that evolution
# reads as one input for each number. the hvs are drawn before the first
# graph, and each graph's node hvs are made only when it is its turn, so the
# node hvs of all graphs at a large dimension are never held at once
def node_hvs(
    graphs: Graphs,
    levels: list[np.ndarray] | None,
    dimension: int,
    rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    if levels is None:
        values = label_hvs(graphs, dimension, rng)
        return (values[nodes].astype(np.int64) for nodes in graphs.nodes)
    hvs = number_hvs(len(levels), dimension, rng)
    return (
        np.stack(
            [
                level_hvs[level[i, : len(nodes)]]
                for level_hvs, level in zip(hvs, levels, strict=True)
            ]
        ).sum(axis=0, dtype=np.int64)
        for i, nodes in enumerate(graphs.nodes)
    )


# counts each node, wherever it is in the graph
def bag_of_nodes(_graphs: Graphs, nodes: Iterable[np.ndarray]) -> np.ndarray:
    return np.stack([hvs.sum(axis=0) for hvs in nodes])


# binds the hv of each node to the sum of the hvs of the nodes it connects
# to, and counts what that gives, so each node counts together with the
# nodes next to it
def nodes_with_neighbors(
    graphs: Graphs, nodes: Iterable[np.ndarray]
) -> np.ndarray:
    out = []
    for hvs, pairs in zip(nodes, graphs.edges, strict=True):
        neighbors = np.zeros_like(hvs)
        np.add.at(neighbors, pairs[:, 0], hvs[pairs[:, 1]])
        out.append((hvs * neighbors).sum(axis=0))
    return np.stack(out)


ENCODERS: dict[str, Callable[[Graphs, Iterable[np.ndarray]], np.ndarray]] = {
    "bag_of_nodes": bag_of_nodes,
    "nodes_with_neighbors": nodes_with_neighbors,
}


def hdc_encoder(
    encode: Callable[[Graphs, Iterable[np.ndarray]], np.ndarray],
    graphs: Graphs,
    levels: list[np.ndarray] | None,
) -> nyshd.Encoder:
    """`encode` as a function of the dimension and a random generator, with
    the node hvs of `node_hvs`."""

    def encoder(dimension: int, rng: np.random.Generator) -> np.ndarray:
        return encode(graphs, node_hvs(graphs, levels, dimension, rng))

    return encoder


def graph_kernels(
    graphs: Graphs, t_maxes: list[int]
) -> dict[int, nyshd.KernelFunction]:
    """NysHD's graph kernel for each `t_max`, over sample numbers. it is the
    propagation kernel of grakel, which spreads the labels of the nodes along
    the connections for up to `t_max` steps and compares graphs by how the
    spread labels fall into bins. with numbers on the nodes, it is grakel's
    kernel for numbers, which spreads the numbers in the same way, and their
    code uses it in place of the labels. as in their code, the kernel is
    fitted on the landmarks and then compares the other graphs with them, all
    the graphs of a call at once and in their order."""
    # the form that grakel's loader gives and their code passes on, each
    # connection and the label or the numbers of each node
    values = graphs.nodes if graphs.numbers is None else graphs.numbers
    their_form = [
        [{(int(a), int(b)) for a, b in pairs}, dict(enumerate(node.tolist()))]
        for node, pairs in zip(values, graphs.edges, strict=True)
    ]
    kind = (
        grakel.kernels.Propagation
        if graphs.numbers is None
        else grakel.kernels.PropagationAttr
    )

    def kernel_for(t_max: int) -> nyshd.KernelFunction:
        # the kernel fitted on the most recent landmarks, and how those
        # landmarks compare with each other. `nyshd.encode` compares the
        # landmarks first and then other graphs with the same landmarks, as
        # their code does
        fitted: dict[bytes, tuple[Any, np.ndarray]] = {}

        def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            key = b.tobytes()
            if key not in fitted:
                # the bins come from random numbers, which their code draws
                # anew on each run. here each set of landmarks gets its own,
                # so seeds differ, and every `t_max` on the same landmarks
                # gets the same ones, so cross-validation compares the
                # settings on the same bins
                model = kind(t_max=t_max, random_state=zlib.crc32(key))
                own = model.fit_transform([their_form[i] for i in b])
                fitted.clear()
                fitted[key] = (model, own)
            model, own = fitted[key]
            if np.array_equal(a, b):
                return np.asarray(own)
            # with labels, when a graph in a call has a label that no
            # landmark has, grakel also counts the first node of the next
            # graph of the call for each graph, so a graph's row depends on
            # the graphs that share its call. the kernel for numbers has no
            # such quirk. `nyshd.encode` makes the calls that their code
            # makes, so the rows are the ones that their code gets
            return np.asarray(model.transform([their_form[i] for i in a]))

        return kernel

    return {t_max: kernel_for(t_max) for t_max in t_maxes}


def main(name: str) -> None:
    graphs = load(name)
    labels = graphs.labels
    # NysHD picks its `t_max` by cross-validation on train, so a validation
    # split is not needed. their code holds train and test in the order of
    # their split, and that order changes what grakel gives
    train, test = nyshd_order(len(labels))
    balanced = name in BALANCED

    def row(label: str, accuracies: list[float]) -> None:
        print(f"{label:40}" + "".join(f"{a:8.3f}" for a in accuracies))

    # the classifiers that give a row its accuracy. most rows use the same
    # nearest centroids as evolution, and the NysHD rows also come with the
    # classifier that their code trains
    def centroid(hvs: np.ndarray, _rng: np.random.Generator) -> float:
        return centroid_accuracy(hvs, labels, train, test, balanced=balanced)

    def retrained(hvs: np.ndarray, rng: np.random.Generator) -> float:
        return retrained_accuracy(
            hvs,
            labels,
            train,
            test,
            rng,
            learning_rate=LEARNING_RATE,
            balanced=balanced,
        )

    print(f"{name}, test {'balanced accuracy' if balanced else 'accuracy'}")
    counts = np.bincount(labels[train])
    most_common = np.full(len(test), counts.argmax())
    row(
        "most common class",
        [accuracy_of(most_common, labels[test], balanced=balanced)],
    )

    # each seed draws different hvs, so hdc rows average over seeds
    print(f"\n{'hdc, by dimension':40}" + "".join(f"{d:8}" for d in DIMENSIONS))
    # the levels of numbers on the nodes come from train only, as in
    # evolution
    levels = None if graphs.numbers is None else node_levels(graphs, train)
    rows: list[tuple[str, nyshd.Encoder, Classifier]] = [
        (label, hdc_encoder(encode, graphs, levels), centroid)
        for label, encode in ENCODERS.items()
    ]
    # NysHD picks its landmarks and its `t_max` from train, so it needs to
    # know the split. the row with their `t_max` uses the value their code
    # sets by hand for this dataset
    kernels = graph_kernels(graphs, T_MAXES)
    encode_nyshd, setting = nyshd.with_chosen_setting(
        kernels, labels, train, test, balanced=balanced
    )
    their_t_max = THEIR_T_MAX[name]
    nyshd_encoders: list[tuple[str, nyshd.Encoder]] = [
        ("nyshd", encode_nyshd),
        (
            f"nyshd, their t_max {their_t_max}",
            partial(nyshd.encode_split, kernels[their_t_max], train, test),
        ),
    ]
    for label, encode in nyshd_encoders:
        rows += [
            (label, encode, centroid),
            (f"{label}, their classifier", encode, retrained),
        ]
    for label, encode, classify in rows:
        accuracies = []
        for dimension in DIMENSIONS:
            runs = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                runs.append(classify(encode(dimension, rng), rng))
            accuracies.append(float(np.mean(runs)))
        row(label, accuracies)
    print("\nnyshd t_max, picked on train")
    for dimension in DIMENSIONS:
        print(f"{dimension:8}  {setting(dimension)}")


if __name__ == "__main__":
    main(sys.argv[1])
