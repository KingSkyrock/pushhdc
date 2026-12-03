"""Loads NysHD's datasets of graphs.

`mutag` is the MUTAG dataset of molecules, where each node is an atom with
its element as a label and each connection is a bond, and each label says if
a molecule causes mutations in bacteria. `nci1` is the NCI1 dataset of
molecules, and each label says if a molecule slows the growth of lung cancer
cells. `enzymes` is the ENZYMES dataset of proteins, where each node is a
part of the protein's structure with 18 numbers that describe it, and each
label is one of 6 classes of enzyme. `bzr` is the BZR dataset of molecules,
where the numbers of each atom are its place in space, and each label says
if a molecule binds to a receptor in the brain. `cox2` is the COX2 dataset
of molecules, with the same numbers on each atom as `bzr`, and each label
says if a molecule blocks the COX-2 enzyme. All come from the TU Dortmund
collection of graph datasets, in the order that NysHD's code loads them, so
their kernel and our encoders see the same graphs.
"""

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pushhdc.levels import level_hvs, levels

DATA = Path(__file__).parents[2] / "data"
URL = "https://www.chrsmrrs.com/graphkerneldatasets/{}.zip"
# the name of each dataset in the collection, and its number of graphs
NAMES = {
    "mutag": "MUTAG",
    "nci1": "NCI1",
    "enzymes": "ENZYMES",
    "bzr": "BZR",
    "cox2": "COX2",
}
SIZES = {"mutag": 188, "nci1": 4110, "enzymes": 600, "bzr": 405, "cox2": 467}
# the datasets whose nodes carry numbers. NysHD's code asks for the numbers
# in place of the node labels whenever a dataset has them, so the encoders
# of these datasets read the numbers and not the labels
WITH_NUMBERS = {"enzymes", "bzr", "cox2"}
# the datasets whose encoders are scored by balanced accuracy (see
# `Evaluator`). on these, guessing the most common class does as well in
# cross-validation on train as every baseline encoder, so plain accuracy
# cannot tell a real encoder from one that guesses that class for every graph
BALANCED = {"bzr", "cox2"}
# each number of a node becomes one of this many levels
LEVELS = 100
# the learning rate of the classifier in NysHD's code, which is the same for
# every dataset of graphs
LEARNING_RATE = 0.1


class Graphs(NamedTuple):
    """the graphs of a dataset. `nodes[i]` holds the label number of each node
    of graph i, `edges[i]` its connections as pairs of node numbers, each
    connection given both ways, and `labels[i]` its class. for a dataset in
    `WITH_NUMBERS`, `numbers[i]` holds the numbers of each node of graph i,
    shaped (nodes, numbers of a node), and otherwise `numbers` is none."""

    nodes: list[np.ndarray]
    edges: list[np.ndarray]
    labels: np.ndarray
    numbers: list[np.ndarray] | None = None


def load(name: str) -> Graphs:
    """the graphs of a dataset in `NAMES`, in the order of NysHD's code. the
    classes are numbered from 0, from the smallest label in the files to the
    largest."""
    if name not in NAMES:
        raise ValueError(f"no dataset {name!r}")
    files = _files(NAMES[name], name in WITH_NUMBERS)
    # node j of the files belongs to graph `owner[j]`, and both count from 1
    owner = _numbers(files["graph_indicator"])
    node_labels = _numbers(files["node_labels"])
    pairs = _numbers(files["A"]).reshape(-1, 2) - 1
    _, labels = np.unique(_numbers(files["graph_labels"]), return_inverse=True)
    # NysHD's split depends on the number and order of the graphs, so a
    # changed or broken file would change which graphs are in test
    if len(labels) != SIZES[name]:
        raise ValueError(
            f"{name} has {len(labels)} graphs, not {SIZES[name]}, so the "
            "files have changed"
        )
    # the nodes of each graph come in one block, so a node's number in its
    # graph is its number in the files less the number of the graph's first
    # node
    if (np.diff(owner) < 0).any():
        raise ValueError(f"the nodes of {name} are not in order of graph")
    starts = np.searchsorted(owner, np.arange(1, len(labels) + 1))
    ends = np.append(starts[1:], len(owner))
    # each connection must be given both ways, or the encoding would read
    # the graphs as having one-way connections
    given = {(int(a), int(b)) for a, b in pairs}
    if any((b, a) not in given for a, b in given):
        raise ValueError(f"the connections of {name} are not given both ways")
    graph_of_pair = owner[pairs[:, 0]] - 1
    nodes, edges = [], []
    for graph, (start, end) in enumerate(zip(starts, ends, strict=True)):
        nodes.append(node_labels[start:end])
        edges.append(pairs[graph_of_pair == graph] - start)
    if "node_attributes" not in files:
        return Graphs(nodes, edges, labels)
    # the numbers are read at full precision, because NysHD's kernel cuts
    # them into bins and a rounded number could fall into another bin
    table = np.array(
        files["node_attributes"].replace(",", " ").split(), dtype=np.float64
    ).reshape(len(owner), -1)
    numbers = [
        table[start:end] for start, end in zip(starts, ends, strict=True)
    ]
    return Graphs(nodes, edges, labels, numbers)


def node_levels(graphs: Graphs, train: np.ndarray) -> list[np.ndarray]:
    """the level of each number of each node, one array shaped (graphs, most
    nodes) for each number of a node, with 0 past a graph's last node. each
    number gets its own levels, cut from the nodes of the `train` graphs
    only, so the test graphs do not change the levels."""
    if graphs.numbers is None:
        raise ValueError("the graphs have no numbers")
    seen = np.concatenate([graphs.numbers[i] for i in train])
    return [
        padded(
            [
                levels(numbers[:, k], seen[:, k], LEVELS)
                for numbers in graphs.numbers
            ]
        )
        for k in range(seen.shape[1])
    ]


def number_hvs(
    count: int, dimension: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """the level hvs of each of `count` numbers of a node. each number gets
    its own level hvs, so the numbers are not alike."""
    return [level_hvs(LEVELS, dimension, rng) for _ in range(count)]


def padded(nodes: list[np.ndarray]) -> np.ndarray:
    """a whole number for each node of each graph, such as its label number
    or a level, in one array shaped (graphs, most nodes). a graph with fewer
    nodes gets 0 past its last node, which an evaluator with `lengths` never
    reads."""
    out = np.zeros((len(nodes), max(len(n) for n in nodes)), dtype=np.int64)
    for i, values in enumerate(nodes):
        out[i, : len(values)] = values
    return out


# the files of a dataset, saved in `data` after the first download, with the
# numbers of the nodes when `numbers` is set
def _files(name: str, numbers: bool) -> dict[str, str]:
    folder = DATA / name.lower()
    kinds = ("A", "graph_indicator", "graph_labels", "node_labels") + (
        ("node_attributes",) if numbers else ()
    )
    if not all((folder / f"{name}_{kind}.txt").exists() for kind in kinds):
        with urllib.request.urlopen(URL.format(name)) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        folder.mkdir(parents=True, exist_ok=True)
        for kind in kinds:
            path = f"{name}/{name}_{kind}.txt"
            (folder / f"{name}_{kind}.txt").write_bytes(archive.read(path))
    return {kind: (folder / f"{name}_{kind}.txt").read_text() for kind in kinds}


# the whole numbers in a file, one or two to a line
def _numbers(text: str) -> np.ndarray:
    return np.array(text.replace(",", " ").split(), dtype=np.int64)
