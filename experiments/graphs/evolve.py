"""Evolves an encoder for one of NysHD's datasets of graphs, and reports its
test accuracy.

Run with `uv run python -m experiments.graphs.evolve mutag`, or `nci1`,
`enzymes`, `bzr` or `cox2` in place of `mutag`. On the datasets in
`BALANCED`, evolution and the report use balanced accuracy.
"""

import sys
from collections.abc import Callable

import numpy as np

from experiments.graphs.datasets import (
    BALANCED,
    LEARNING_RATE,
    Graphs,
    load,
    node_levels,
    number_hvs,
    padded,
)
from experiments.protocol import evolve_and_report, nyshd_split
from pushhdc.inputs import Lookup

DIMENSION = 256
SEED = 0


def graph_inputs(
    graphs: Graphs, train: np.ndarray, dimension: int
) -> Callable[[int], list[np.ndarray | Lookup]]:
    """the inputs of every graph, made from the hvs of a codebook. each node
    of a graph is a unit. its input is the hv of its label, as a `Lookup` of
    the label hvs and the label numbers, or with numbers on the nodes, one
    `Lookup` for each number, of its level hvs and the level of each node.
    the levels come from `train` only. the nodes of a graph have no order, so
    there is no input for the place of a node."""
    if graphs.numbers is not None:
        levels = node_levels(graphs, train)

        def numbers(codebook: int) -> list[np.ndarray | Lookup]:
            rng = np.random.default_rng(codebook)
            hvs = number_hvs(len(levels), dimension, rng)
            return [
                Lookup(level_hvs, level)
                for level_hvs, level in zip(hvs, levels, strict=True)
            ]

        return numbers

    symbols = padded(graphs.nodes)
    count = int(symbols.max()) + 1

    def labels(codebook: int) -> list[np.ndarray | Lookup]:
        rng = np.random.default_rng(codebook)
        hv = np.array([-1, 1], dtype=np.int8)
        return [Lookup(rng.choice(hv, size=(count, dimension)), symbols)]

    return labels


def main(name: str) -> None:
    graphs = load(name)
    # cross-validation does a validation split's job, so evolution sees all of
    # train. test stays out until the end
    train, test = nyshd_split(len(graphs.labels))
    # `edges` gives the connections between the nodes, so a shift sums the
    # nodes a set number of steps away
    print(
        evolve_and_report(
            graph_inputs(graphs, train, DIMENSION),
            graphs.labels,
            train,
            test,
            seed=SEED,
            unit_ops=True,
            lengths=[len(nodes) for nodes in graphs.nodes],
            edges=graphs.edges,
            learning_rate=LEARNING_RATE,
            balanced_accuracy=name in BALANCED,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
