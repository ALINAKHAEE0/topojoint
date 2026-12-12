"""Evaluate saved design grids using only freshly extracted features."""

import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from torch_geometric.data import Batch

from data.build_dataset import designs, sample
from data.geometry import graph
from model.criteria import compute_metrics, is_geometrically_reusable, observed, relevance
from model.train_and_eval import encode, train, triplets

SEEDS = (13, 37, 71)
STEPS = 80
BASE = ("Properties", "Geometry", "Graph statistics", "Constraints")
MODES = ("MLP", "GINE", "No edge attributes", "No semantics", "No relative geometry", "World frame")
CASES = (
    "test",
    "angle",
    "topology",
    "absent",
    "translation",
    "rotation",
    "permutation",
    "millimetres",
    "tessellation",
    "feature noise",
)


def describe(g, method):
    x = g.x.numpy()
    vol = float(np.sum(x[:, 11] ** 3))
    if method == "Properties":
        return [vol * 100, x[x[:, 1] == 1, 10][0] * 10, x[x[:, 2] == 1, 9][0] * 100]
    if method == "Graph statistics":
        return [*x[:, :5].sum(0), g.num_edges / 10, vol * 100]
    if method == "Geometry":
        return np.r_[x.mean(0), x.std(0)]
    return observed(g)


def score(method, qs, lib):
    if method == "Constraints":
        return np.array([[float(is_geometrically_reusable(q, c)) for c in lib] for q in qs])
    if method in BASE:
        return -cdist(qs, lib)
    return qs @ lib.T


def permute(g):
    order = torch.arange(g.num_nodes - 1, -1, -1)
    result = g.clone()
    result.x = g.x[order]
    result.edge_index = order[g.edge_index]
    return result


def data():
    rng = torch.Generator().manual_seed(307)
    specs = {
        k: designs(k)
        for k in (
            "train",
            "validation",
            "calibration",
            "test",
            "angle",
            "topology",
            "absent",
            "gallery",
            "angle_gallery",
            "topology_gallery",
        )
    }
    local, world = {}, {}
    for k, joints in specs.items():
        local[k] = [sample(j)[1] for j in joints]
    world.update(local)
    for k, options in [
        ("translation", dict(offset=(12.0, -7.0, 3.0))),
        (
            "rotation",
            dict(rotation=Rotation.from_euler("xyz", [17, 31, 53], degrees=True).as_matrix()),
        ),
        ("millimetres", dict(millimetres=True)),
        ("tessellation", dict(deflection=0.00002)),
    ]:
        pairs = [sample(j, **options) for j in specs["test"]]
        local[k] = [g for m, g in pairs]
        world[k] = [graph(m, local=False) for m, g in pairs]
    local["permutation"] = [permute(g) for g in local["test"]]
    local["feature noise"] = [g.clone() for g in local["test"]]
    for g in local["feature noise"]:
        g.x[:, 5:11] += torch.randn((g.num_nodes, 6), generator=rng) * 0.002
        g.x[:, 8:11].clamp_(min=1e-5)
    world.update({k: local[k] for k in ("permutation", "feature noise")})
    return specs, local, world


def library(k):
    return k + "_gallery" if k in ("angle", "topology") else "gallery"


def truth_sets(specs):
    truth = {}
    for k in (*CASES, "validation", "calibration"):
        truth[k] = relevance(specs.get(k, specs["test"]), specs[library(k)])
        absent = k in ("absent", "calibration")
        if any(bool(row) == absent for row in truth[k]):
            raise ValueError(f"Unexpected answerability in {k}")
    return truth


def threshold(pos, neg):
    # Maximise balanced accuracy on held-out calibration queries. High cutoff wins ties.
    choices = np.unique(np.r_[pos, neg, np.nextafter(max(max(pos), max(neg)), np.inf)])
    return float(max(choices, key=lambda t: ((pos >= t).mean() + (neg < t).mean(), t)))


@torch.no_grad()
def evaluate(method, graphs, truth, net=None):
    def embed(gs):
        if net is None:
            return [describe(g, method) for g in gs]
        return encode(net, Batch.from_data_list(gs)).numpy()

    embeds = {k: embed(gs) for k, gs in graphs.items() if k != "train"}
    scores = {k: score(method, embeds[k], embeds[library(k)]) for k in truth}
    cutoff = threshold(scores["validation"].max(1), scores["calibration"].max(1))
    report = {}
    for k, s in scores.items():
        ranks = np.argsort(-s, axis=1, kind="stable")
        row = compute_metrics(ranks, truth[k])
        row["accept_rate"] = float((s.max(1) >= cutoff).mean())
        if k in (
            "translation",
            "rotation",
            "permutation",
            "millimetres",
            "tessellation",
            "feature noise",
        ):
            row["same_top1"] = float(np.mean(s.argmax(1) == scores["test"].argmax(1)))
            row["max_score_delta"] = float(np.max(np.abs(s - scores["test"])))
        report[k] = row
    order = np.argsort(-scores["test"], axis=1, kind="stable")
    report["failures"] = [
        dict(query=i, retrieved=int(r[0]), relevant=sorted(truth["test"][i]))
        for i, r in enumerate(order)
        if r[0] not in truth["test"][i]
    ][:5]
    report["threshold"] = cutoff
    report["parameters"] = sum(p.numel() for p in net.parameters()) if net else 0
    start = perf_counter()
    for _ in range(5):
        score(method, embed(graphs["test"]), embeds["gallery"])
    report["ms_per_query"] = (perf_counter() - start) * 200 / len(order)
    top = [
        [dict(index=int(j), score=float(scores["test"][i, j])) for j in r[:5]]
        for i, r in enumerate(order)
    ]
    return report, top


def summarize(runs):
    summary = {}
    for k in CASES:
        summary[k] = {}
        for metric, value in runs[0][k].items():
            if isinstance(value, (int, float)):
                vs = [r[k][metric] for r in runs]
                summary[k][metric] = dict(
                    mean=float(np.mean(vs)), sd=float(np.std(vs, ddof=1)) if len(vs) > 1 else None
                )
    return summary


def main():
    torch.set_num_threads(1)
    specs, local, world = data()
    truth = truth_sets(specs)
    out = dict(
        platform=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        versions={
            n: version(n) for n in ("torch", "torch-geometric", "ifcopenshell", "numpy", "scipy")
        },
        threads=1,
        seeds=SEEDS,
        steps=STEPS,
        sizes={k: len(v) for k, v in specs.items()},
        runs={},
        summary={},
    )
    out["ranges"] = {
        k: [min(v), max(v)]
        for k, v in [
            ("nodes", [g.num_nodes for g in local["train"]]),
            ("directed_edges", [g.num_edges for g in local["train"]]),
        ]
    }
    top = {}
    for method in BASE:
        r, top[method] = evaluate(method, local, truth)
        out["runs"][method] = [r]
    for seed in SEEDS:
        samples = triplets(specs["train"], seed, STEPS)
        for method in MODES:
            graphs = world if method == "World frame" else local
            net = train(graphs["train"], method, seed, samples)
            row, order = evaluate(method, graphs, truth, net)
            row["seed"] = seed
            out["runs"].setdefault(method, []).append(row)
            if seed == SEEDS[0] and method in ("MLP", "GINE"):
                top[method] = order
            print(seed, method, row["test"]["Hit@1"], flush=True)
    for name, runs in out["runs"].items():
        out["summary"][name] = summarize(runs)
    for filename, obj in [("results", out), ("rankings", top)]:
        Path(f"evidence/{filename}.json").write_text(
            json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    main()
