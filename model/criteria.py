"""One relevance predicate for sampling, evaluation and inspection."""

import math

import numpy as np


def observed(g):
    """Infer fields from local IFC features, without sample names or generation labels."""
    x = g.x.numpy()
    beam = x[x[:, 1] == 1]
    plates = x[x[:, 2] == 1]
    if len(beam) != 1 or not len(plates):
        raise ValueError("Expected a single beam and at least one plate")
    h = float(beam[0, 10])
    ph = float(plates[0, 10])
    return dict(
        beam_height_m=h,
        plate_height_m=ph,
        skew_deg=math.degrees(math.atan2(beam[0, 12], beam[0, 13])),
        bolts=int(x[:, 3].sum()),
        plates=len(plates),
        extended=ph - h > 0.04,
    )


def evaluate_geometric_fit(q, c):
    delta = abs(q["skew_deg"] - c["skew_deg"])
    height = abs(q["plate_height_m"] - c["plate_height_m"])
    if "config_idx" in q:
        # Legacy metadata inspection only. Same rule as the historical evaluator.
        same = q["config_idx"] == c["config_idx"]
        web = q["config_name"] in {"fin_plate_web", "single_angle_web"}
        fits = (
            c["plate_height_m"] <= q["clear_web_height_m"] + 0.005
            if web
            else abs(c["plate_height_m"] - q["beam_height_m"]) <= 0.11
        )
    else:
        same = all(q[k] == c[k] for k in ("bolts", "plates", "extended"))
        fits = height <= 0.0500001
    status = (
        "INCOMPATIBLE TOPOLOGY"
        if not same
        else "ANGLE EXCEEDS TOLERANCE"
        if delta > 10.00001
        else "PLATE HEIGHT MISMATCH"
        if not fits
        else "SCREEN PASSED"
    )
    return dict(
        passed=status == "SCREEN PASSED",
        status=status,
        angle_delta_deg=delta,
        height_delta_mm=1000 * height,
    )


def is_geometrically_reusable(q, c):
    """Historical API name. Returns a synthetic similarity label only."""
    return evaluate_geometric_fit(q, c)["passed"]


def relevance(queries, gallery):
    candidates = [c.labels() for c in gallery]
    return [
        {i for i, c in enumerate(candidates) if is_geometrically_reusable(q.labels(), c)}
        for q in queries
    ]


def compute_metrics(ranks, truth, ks=(1, 3, 5)):
    if not truth or len(ranks) != len(truth):
        raise ValueError("Expected paired queries")
    rows = []
    for order, valid in zip(ranks, truth):
        if len(set(order)) != len(order):
            raise ValueError("Duplicate candidate")
        if not valid:
            continue
        hits = [rank for rank, j in enumerate(order, 1) if j in valid]
        row = {
            "MRR": 1 / hits[0] if hits else 0.0,
            "MAP": sum(i / rank for i, rank in enumerate(hits, 1)) / len(valid),
        }
        for k in ks:
            count = sum(r <= k for r in hits)
            row.update(
                {
                    f"Hit@{k}": float(count > 0),
                    f"Recall@{k}": count / len(valid),
                    f"Precision@{k}": count / k,
                }
            )
        rows.append(row)
    result = dict(
        queries=len(truth),
        answerable=len(rows),
        no_match=len(truth) - len(rows),
        coverage=len(rows) / len(truth),
        returned_fraction=sum(len(x) > 0 for x in ranks) / len(truth),
    )
    if not rows:
        return dict(result, ranking=None, reason="No relevant candidates in the gallery")
    result.update({k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
    return result
