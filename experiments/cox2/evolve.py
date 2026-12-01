"""Evolves and evaluates a PushHDC graph encoder for TUDataset COX2.

Run with `uv run --with torch-hd --with scikit-learn python -m experiments.cox2.evolve`.
"""

import numpy as np
import torch
from torchhd.models import Centroid

from experiments.cox2.dataset import Graph, load, split
from experiments.protocol import evolve_and_report
from pushhdc.evaluation import Evaluator
from pushhdc.evolution import evolve
from pushhdc.pyshgp.gp.genome import genome_to_code

DIMENSION = 1024
SEEDS = (0, 1, 2)
WORKERS = 1
PERCEPTRON_EPOCHS = 15
PERCEPTRON_LR = 0.05


def _standardize_node_features(
    graphs: list[Graph], seen_idx: np.ndarray
) -> list[np.ndarray]:
    """Standardizes continuous node feature columns using `seen` split stats."""
    seen_nf = np.concatenate(
        [graphs[i].node_features for i in seen_idx], axis=0
    )
    is_binary = np.all((seen_nf == 0.0) | (seen_nf == 1.0), axis=0)
    mean = seen_nf.mean(axis=0, dtype=np.float32)
    std = seen_nf.std(axis=0, dtype=np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    cont_cols = ~is_binary
    out: list[np.ndarray] = []
    for g in graphs:
        nf = g.node_features.astype(np.float32).copy()
        if np.any(cont_cols):
            nf[:, cont_cols] = (nf[:, cont_cols] - mean[cont_cols]) / std[
                cont_cols
            ]
        out.append(nf)
    return out


def _quantize_sign(x: np.ndarray) -> np.ndarray:
    q = np.sign(x).astype(np.float32)
    q[q == 0.0] = 1.0
    return q


def _pooled_graph_channels(
    standardized_features: list[np.ndarray],
    graphs: list[Graph],
    codebook: int,
    dimension: int,
) -> list[np.ndarray]:
    """Builds per-graph `(num_graphs, 1, dimension)` node and neighbor channels."""
    rng = np.random.default_rng(codebook)
    in_dim = standardized_features[0].shape[1]
    proj = rng.standard_normal((in_dim, dimension), dtype=np.float32)
    edge_role = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32), size=(dimension,)
    )

    node_ch = np.zeros((len(graphs), 1, dimension), dtype=np.float32)
    nbr_ch = np.zeros((len(graphs), 1, dimension), dtype=np.float32)

    for idx, (nf, g) in enumerate(
        zip(standardized_features, graphs, strict=True)
    ):
        n = len(nf)
        if n == 0:
            continue
        node_hvs = _quantize_sign(np.tanh(nf @ proj))
        node_pooled = _quantize_sign(node_hvs.sum(axis=0))
        node_ch[idx, 0] = node_pooled

        if len(g.edges) > 0:
            src = g.edges[:, 0]
            dst = g.edges[:, 1]
            valid = (src >= 0) & (src < n) & (dst >= 0) & (dst < n)
            src = src[valid]
            dst = dst[valid]
            if len(src) > 0:
                msgs = node_hvs[src] * edge_role
                agg = np.zeros((n, dimension), dtype=np.float32)
                np.add.at(agg, dst, msgs)
                deg = (
                    np.bincount(dst, minlength=n)
                    .clip(min=1)[:, None]
                    .astype(np.float32)
                )
                nbr_ch[idx, 0] = _quantize_sign((agg / deg).sum(axis=0))
            else:
                nbr_ch[idx, 0] = node_pooled
        else:
            nbr_ch[idx, 0] = node_pooled

    return [node_ch, nbr_ch]


def _eval_perceptron_centroid(
    hvs: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = PERCEPTRON_EPOCHS,
    lr: float = PERCEPTRON_LR,
) -> float:
    """Evaluates encoded HVs using normalized class centroids + Perceptron updates."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(hvs.reshape(len(hvs), -1)).to(
        device=device, dtype=torch.float32
    )
    x = torch.nn.functional.normalize(x, dim=-1)
    y = torch.from_numpy(labels).to(device=device, dtype=torch.long)

    num_classes = int(labels.max()) + 1
    model = Centroid(x.shape[-1], num_classes).to(device)
    with torch.no_grad():
        model.add(x[train_idx], y[train_idx])
        for _ in range(epochs):
            weights = torch.nn.functional.normalize(model.weight, dim=-1)
            preds = (x[train_idx] @ weights.T).argmax(dim=1)
            for i, sample_idx in enumerate(train_idx):
                true_c = int(y[sample_idx].item())
                pred_c = int(preds[i].item())
                if pred_c != true_c:
                    model.weight[true_c] += lr * x[sample_idx]
                    model.weight[pred_c] -= lr * x[sample_idx]
        weights = torch.nn.functional.normalize(model.weight, dim=-1)
        test_preds = (x[test_idx] @ weights.T).argmax(dim=1)
    return float((test_preds == y[test_idx]).float().mean().item())


def main() -> None:
    graphs, labels = load()
    train, val, test = split(labels, seed=0)
    seen = np.concatenate([train, val])
    std_features = _standardize_node_features(graphs, seen)

    perc_scores: list[float] = []
    for s in SEEDS:

        def inputs(codebook: int, seed: int = s) -> list[np.ndarray]:
            return _pooled_graph_channels(
                std_features, graphs, codebook + seed, DIMENSION
            )

        protocol_out = evolve_and_report(
            inputs,
            labels,
            seen,
            test,
            seed=s,
            unit_ops=True,
            workers=WORKERS,
        )

        evaluator = Evaluator(inputs(0), labels, seen, seed=s)
        result = evolve(evaluator.spawner(), evaluator, seed=s, workers=WORKERS)
        encoded_hvs, cost = evaluator.encode(result.best_genome)
        perc_acc = (
            _eval_perceptron_centroid(encoded_hvs, labels, seen, test)
            if encoded_hvs is not None
            else 0.0
        )
        perc_scores.append(perc_acc)

        print(f"=== seed {s} (dim={DIMENSION}) ===")
        print(protocol_out)
        if encoded_hvs is not None:
            print(
                f"evolved genome: {genome_to_code(result.best_genome)} | "
                f"cost: {cost} | perc-tuned test acc: {perc_acc:.3f}\n"
            )

    print(
        f"mean evolved + perceptron-tuned test accuracy across seeds {list(SEEDS)}: "
        f"{float(np.mean(perc_scores)):.3f}"
    )


if __name__ == "__main__":
    main()
