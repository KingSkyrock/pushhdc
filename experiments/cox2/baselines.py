"""Baselines for TUDataset COX2 graph classification with Perceptron tuning, cost & op counts.

Run with:
`uv run --with torch-hd --with scikit-learn python -m experiments.cox2.baselines`
"""

from dataclasses import dataclass

import numpy as np
import torch
import torchhd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torchhd.models import Centroid

from experiments.cox2.dataset import Graph, load, split

DIMENSIONS = (256, 1024, 4096)
SEEDS = range(5)
PERCEPTRON_EPOCHS = 15
PERCEPTRON_LR = 0.05


@dataclass
class OpCounter:
    binds: int = 0
    bundles: int = 0
    permutes: int = 0

    @property
    def total(self) -> int:
        return self.binds + self.bundles + self.permutes


def _standardize_features(
    graphs: list[Graph], seen_idx: np.ndarray
) -> list[Graph]:
    # Standardize continuous columns using seen split stats; leave binary/one-hot columns intact
    seen_nf = np.concatenate(
        [graphs[i].node_features for i in seen_idx], axis=0
    )
    is_binary = np.all((seen_nf == 0.0) | (seen_nf == 1.0), axis=0)
    mean = seen_nf.mean(axis=0)
    std = np.where(seen_nf.std(axis=0) < 1e-6, 1.0, seen_nf.std(axis=0))

    out: list[Graph] = []
    for g in graphs:
        nf = g.node_features.copy()
        cont_cols = ~is_binary
        if np.any(cont_cols):
            nf[:, cont_cols] = (nf[:, cont_cols] - mean[cont_cols]) / std[
                cont_cols
            ]
        out.append(Graph(node_features=nf, edges=g.edges, label=g.label))
    return out


def graph_summary_features(graphs: list[Graph]) -> np.ndarray:
    feats = []
    for g in graphs:
        nf = g.node_features
        mean_f = nf.mean(axis=0)
        sum_f = nf.sum(axis=0)
        num_nodes = float(len(nf))
        num_edges = float(len(g.edges))
        avg_deg = (2.0 * num_edges / num_nodes) if num_nodes > 0 else 0.0
        feats.append(
            np.concatenate([mean_f, sum_f, [num_nodes, num_edges, avg_deg]])
        )
    return np.stack(feats).astype(np.float32)


def _node_hvs(
    g: Graph, proj: torch.Tensor, device: torch.device, ops: OpCounter
) -> torch.Tensor:
    x = torch.from_numpy(g.node_features).to(device=device, dtype=torch.float32)
    h = torch.tanh(x @ proj)
    ops.bundles += max(0, len(g.node_features) - 1)
    return torchhd.hard_quantize(h)


def encode_node_bundle(
    graphs: list[Graph],
    dim: int,
    seed: int,
    device: torch.device,
    ops: OpCounter,
) -> tuple[torch.Tensor, int]:
    gen = torch.Generator(device=device).manual_seed(seed)
    in_dim = graphs[0].node_features.shape[1]
    proj = torch.randn((in_dim, dim), generator=gen, device=device)
    out = []
    for g in graphs:
        nodes = _node_hvs(g, proj, device, ops)
        if len(nodes) == 0:
            out.append(torch.zeros(dim, device=device))
            continue
        hv = torchhd.multiset(nodes)
        ops.bundles += max(0, len(nodes) - 1)
        out.append(torchhd.hard_quantize(hv))
    # Equivalent Push program instruction cost: 0 HV bind/permute/bundle instructions
    return torch.stack(out), 0


def encode_neighbor_graph(
    graphs: list[Graph],
    dim: int,
    seed: int,
    device: torch.device,
    ops: OpCounter,
) -> tuple[torch.Tensor, int]:
    gen = torch.Generator(device=device).manual_seed(seed)
    in_dim = graphs[0].node_features.shape[1]
    proj = torch.randn((in_dim, dim), generator=gen, device=device)
    edge_role = torchhd.random(1, dim, generator=gen, device=device).squeeze(0)

    out = []
    for g in graphs:
        nodes = _node_hvs(g, proj, device, ops)
        n = len(nodes)
        if n == 0:
            out.append(torch.zeros(dim, device=device))
            continue
        acc = nodes.sum(dim=0)
        ops.bundles += max(0, n - 1)
        if len(g.edges) > 0:
            src = torch.from_numpy(g.edges[:, 0]).to(
                device=device, dtype=torch.long
            )
            dst = torch.from_numpy(g.edges[:, 1]).to(
                device=device, dtype=torch.long
            )
            msg = torchhd.bind(nodes[src], edge_role.expand(len(src), -1))
            ops.binds += len(src)
            agg = torch.zeros((n, dim), device=device, dtype=msg.dtype)
            agg.index_add_(0, dst, msg)
            ops.bundles += len(src)
            # Degree-normalized neighbor bundle so high-degree nodes don't overpower features
            deg = (
                torch.bincount(dst, minlength=n)
                .clamp(min=1)
                .unsqueeze(1)
                .to(agg.dtype)
            )
            norm_agg = (agg / deg).sum(dim=0)
            ops.bundles += max(0, n - 1)
            acc = acc + norm_agg
            ops.bundles += 1
        out.append(torchhd.hard_quantize(acc))
    # Equivalent Push program instruction cost: 2 HV instructions (1 bind + 1 bundle)
    return torch.stack(out), 2


def fit_eval_centroid(
    hvs: torch.Tensor,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    epochs: int = PERCEPTRON_EPOCHS,
    lr: float = PERCEPTRON_LR,
) -> float:
    x_train = torch.nn.functional.normalize(hvs[train_idx].float(), dim=-1)
    y_train = torch.from_numpy(labels[train_idx]).to(
        device=hvs.device, dtype=torch.long
    )
    x_test = torch.nn.functional.normalize(hvs[test_idx].float(), dim=-1)
    y_test = torch.from_numpy(labels[test_idx]).to(
        device=hvs.device, dtype=torch.long
    )

    num_classes = int(max(y_train.max(), y_test.max()).item()) + 1
    model = Centroid(x_train.shape[-1], num_classes).to(hvs.device)
    with torch.no_grad():
        model.add(x_train, y_train)
        for _ in range(epochs):
            weights = torch.nn.functional.normalize(model.weight, dim=-1)
            preds = (x_train @ weights.T).argmax(dim=1)
            for i in range(len(x_train)):
                true_c = int(y_train[i].item())
                pred_c = int(preds[i].item())
                if pred_c != true_c:
                    model.weight[true_c] += lr * x_train[i]
                    model.weight[pred_c] -= lr * x_train[i]
        weights = torch.nn.functional.normalize(model.weight, dim=-1)
        test_preds = (x_test @ weights.T).argmax(dim=1)
    return float((test_preds == y_test).float().mean().item())


def main() -> None:
    raw_graphs, labels = load()
    train, val, test = split(labels, seed=0)
    seen = np.concatenate([train, val])
    graphs = _standardize_features(raw_graphs, seen)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def row(name: str, vals: list[float], cost: int | None = None) -> None:
        cost_str = f"{cost:>6}" if cost is not None else f"{'-':>6}"
        print(f"{name:26}{cost_str}" + "".join(f"{v:8.3f}" for v in vals))

    print(f"{'model':26}{'cost':>6}{'acc':>8}")
    _, counts = np.unique(labels[test], return_counts=True)
    row("majority class", [float(counts.max() / len(test))])

    x_tab = graph_summary_features(graphs)
    for name, clf in [
        ("logistic regression", LogisticRegression(max_iter=2000)),
        (
            "random forest",
            RandomForestClassifier(random_state=0, n_estimators=200),
        ),
    ]:
        clf.fit(x_tab[seen], labels[seen])
        row(name, [float(clf.score(x_tab[test], labels[test]))])

    print(
        f"\n{'torchhd (+perc), by dim':26}{'cost':>6}"
        + "".join(f"{d:8}" for d in DIMENSIONS)
    )
    encoders = [
        ("node_bundle", encode_node_bundle),
        ("neighbor_graph", encode_neighbor_graph),
    ]
    for name, fn in encoders:
        accs = []
        op_totals = []
        cost = 0
        for dim in DIMENSIONS:
            seed_scores = []
            dim_ops = []
            for s in SEEDS:
                ops = OpCounter()
                hvs, cost = fn(graphs, dim, s, device, ops)
                seed_scores.append(fit_eval_centroid(hvs, labels, seen, test))
                dim_ops.append(ops.total)
            accs.append(float(np.mean(seed_scores)))
            op_totals.append(int(np.mean(dim_ops)))
        row(name, accs, cost=cost)
        print(
            f"{'  avg hv ops (bind+bundle+perm)':32}"
            + "".join(f"{o:8}" for o in op_totals)
        )


if __name__ == "__main__":
    main()
