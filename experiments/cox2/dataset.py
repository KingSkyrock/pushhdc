"""Loads the TUDataset COX2 graph classification dataset."""

from dataclasses import dataclass

import numpy as np

from experiments.graphs import datasets


@dataclass(frozen=True)
class Graph:
    node_features: np.ndarray  # (num_nodes, num_features) float32
    edges: np.ndarray  # (num_edges, 2) int64, local node indices 0..num_nodes-1
    label: int  # 0..num_classes-1


def load() -> tuple[list[Graph], np.ndarray]:
    """Loads COX2 graphs and returns `(graphs, labels)`."""
    # the loader of the graph experiments downloads the files and gives the
    # graphs in the order of NysHD's code, so these baselines see the same
    # graphs as NysHD and the evolved encoders. the features of a node are
    # its numbers, then its label as a one-hot
    graphs = datasets.load("cox2")
    if graphs.numbers is None:
        raise ValueError("COX2 should have numbers on its nodes")
    first = min(int(nodes.min()) for nodes in graphs.nodes)
    count = max(int(nodes.max()) for nodes in graphs.nodes) - first + 1
    one_hot = np.eye(count, dtype=np.float32)
    out = [
        Graph(
            node_features=np.concatenate(
                [numbers.astype(np.float32), one_hot[nodes - first]], axis=1
            ),
            edges=edges,
            label=int(label),
        )
        for numbers, nodes, edges, label in zip(
            graphs.numbers,
            graphs.nodes,
            graphs.edges,
            graphs.labels,
            strict=True,
        )
    ]
    return out, graphs.labels
