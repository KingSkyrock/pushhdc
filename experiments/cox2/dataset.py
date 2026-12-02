"""Loads the TUDataset COX2 graph classification dataset and splits it."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parents[2] / "data" / "COX2"
PREFIX = "COX2"


@dataclass(frozen=True)
class Graph:
    node_features: np.ndarray  # (num_nodes, num_features) float32
    edges: np.ndarray  # (num_edges, 2) int64, local node indices 0..num_nodes-1
    label: int  # 0..num_classes-1


def _read_matrix(path: Path, dtype: type) -> np.ndarray:
    rows: list[list[float]] = []
    for line in path.read_text().splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        tokens = [
            tok.strip()
            for tok in cleaned.replace(",", " ").split()
            if tok.strip()
        ]
        rows.append([float(tok) for tok in tokens])
    if not rows:
        return np.empty((0, 0), dtype=dtype)
    return np.asarray(rows, dtype=dtype)


def load(data_dir: Path = DATA_DIR) -> tuple[list[Graph], np.ndarray]:
    """Loads COX2 graphs and returns `(graphs, labels)`."""
    indicator = (
        _read_matrix(
            data_dir / f"{PREFIX}_graph_indicator.txt", np.int64
        ).ravel()
        - 1
    )
    raw_graph_labels = _read_matrix(
        data_dir / f"{PREFIX}_graph_labels.txt", np.int64
    ).ravel()
    _, labels = np.unique(raw_graph_labels, return_inverse=True)

    edges_global = _read_matrix(data_dir / f"{PREFIX}_A.txt", np.int64) - 1

    node_parts: list[np.ndarray] = []
    attr_path = data_dir / f"{PREFIX}_node_attributes.txt"
    if attr_path.exists():
        attrs = _read_matrix(attr_path, np.float32)
        if attrs.ndim == 1:
            attrs = attrs[:, None]
        node_parts.append(attrs.astype(np.float32))

    nlabels_path = data_dir / f"{PREFIX}_node_labels.txt"
    if nlabels_path.exists():
        nlabels = _read_matrix(nlabels_path, np.int64).ravel()
        nlabels = nlabels - nlabels.min()
        one_hot = np.eye(int(nlabels.max()) + 1, dtype=np.float32)[nlabels]
        node_parts.append(one_hot)

    if node_parts:
        all_node_feats = np.concatenate(node_parts, axis=1)
    else:
        all_node_feats = np.ones((len(indicator), 1), dtype=np.float32)

    num_graphs = len(labels)
    graph_nodes: list[np.ndarray] = [
        np.flatnonzero(indicator == g_idx) for g_idx in range(num_graphs)
    ]

    # Map global node index -> (graph_idx, local_node_idx)
    global_to_local = np.empty((len(indicator), 2), dtype=np.int64)
    for g_idx, nodes in enumerate(graph_nodes):
        global_to_local[nodes, 0] = g_idx
        global_to_local[nodes, 1] = np.arange(len(nodes), dtype=np.int64)

    per_graph_edges: list[list[tuple[int, int]]] = [
        [] for _ in range(num_graphs)
    ]
    for u, v in edges_global:
        if u < 0 or v < 0 or u >= len(indicator) or v >= len(indicator):
            continue
        gu, lu = global_to_local[u]
        gv, lv = global_to_local[v]
        if gu == gv:
            per_graph_edges[gu].append((int(lu), int(lv)))

    graphs: list[Graph] = []
    for g_idx in range(num_graphs):
        nodes = graph_nodes[g_idx]
        g_edges = (
            np.asarray(per_graph_edges[g_idx], dtype=np.int64)
            if per_graph_edges[g_idx]
            else np.empty((0, 2), dtype=np.int64)
        )
        graphs.append(
            Graph(
                node_features=all_node_feats[nodes],
                edges=g_edges,
                label=int(labels[g_idx]),
            )
        )

    return graphs, labels


def split(
    labels: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 60/20/20 train, validation, and test split."""
    rng = np.random.default_rng(seed)
    train, validation, test = [], [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train_end = round(0.6 * len(indices))
        val_end = round(0.8 * len(indices))
        train.extend(indices[:train_end])
        validation.extend(indices[train_end:val_end])
        test.extend(indices[val_end:])
    return np.sort(train), np.sort(validation), np.sort(test)
