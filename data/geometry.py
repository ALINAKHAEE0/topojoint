"""IFC meshes in SI metres and a directed spatial proximity graph."""

from collections import Counter
from dataclasses import dataclass

import ifcopenshell as ios
import ifcopenshell.geom
import ifcopenshell.util.placement
import ifcopenshell.util.unit
import numpy as np
import torch
from torch_geometric.data import Data

TYPES = ("IfcColumn", "IfcBeam", "IfcPlate", "IfcMechanicalFastener", "IfcMember")


@dataclass
class Mesh:
    kind: str
    guid: str
    vertices: np.ndarray
    faces: np.ndarray
    placement: np.ndarray
    volume: float


def mesh_volume(v, f):
    if len(v) < 4 or len(f) < 4 or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("invalid vertices or faces")
    a, b, c = (v - v.mean(0))[f].transpose(1, 0, 2)
    if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-14):
        raise ValueError("degenerate triangle")
    sides = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    codes = sides[:, 0] * len(v) + sides[:, 1]
    if not np.array_equal(np.sort(codes), np.sort(sides[:, 1] * len(v) + sides[:, 0])) or np.unique(
        codes
    ).size != len(codes):
        raise ValueError("open, non-manifold or inconsistently wound mesh")
    volume = abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6
    if not np.isfinite(volume) or volume <= 1e-12:
        raise ValueError("invalid volume")
    return volume


def extract(model, deflection=0.001):
    scale = ios.util.unit.calculate_unit_scale(model)
    if (
        not ios.util.unit.get_project_unit(model, "LENGTHUNIT")
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("missing or invalid length unit")
    settings = ios.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("mesher-linear-deflection", deflection)
    settings.set("mesher-angular-deflection", 0.8 if deflection >= 0.001 else 0.12)
    meshes, issues = [], []
    ids = Counter(e.GlobalId for e in model.by_type("IfcRoot"))
    for el in model.by_type("IfcElement"):
        kind = next((k for k in TYPES if el.is_a(k)), None)
        if not kind:
            continue
        guid = el.GlobalId
        try:
            if (
                not guid
                or len(guid) != 22
                or ids[guid] != 1
                or ios.guid.compress(ios.guid.expand(guid)) != guid
            ):
                raise ValueError("missing, malformed or duplicate GlobalId")
            if not el.Representation:
                raise ValueError("missing representation")
            if not el.ObjectPlacement or not el.ObjectPlacement.is_a("IfcLocalPlacement"):
                raise ValueError("unsupported placement")
            matrix = ios.util.placement.get_local_placement(el.ObjectPlacement)
            matrix[:3, 3] *= scale
            r = matrix[:3, :3]
            if (
                not np.isfinite(matrix).all()
                or not np.allclose(r.T @ r, np.eye(3))
                or np.linalg.det(r) < 0
            ):
                raise ValueError("invalid rigid frame")
            shape = ios.geom.create_shape(settings, el)
            v = np.asarray(shape.geometry.verts).reshape(-1, 3)
            f = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
            meshes.append(Mesh(kind, guid, v, f, matrix, mesh_volume(v, f)))
        except Exception as exc:
            issues.append(
                dict(id=el.id(), guid=guid, kind=kind, reason=str(exc).split(". Product:")[0][:140])
            )
    return meshes, issues


def graph(meshes, local=True, threshold=0.045):
    if not meshes or threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Need meshes and a finite nonnegative threshold")
    columns = [m for m in meshes if m.kind == "IfcColumn"]
    if local and len(columns) != 1:
        raise ValueError("Local graph needs exactly one reference column")
    frame = columns[0].placement if local else np.eye(4)
    bounds = []
    features = []
    for m in meshes:
        v = (m.vertices - frame[:3, 3]) @ frame[:3, :3]
        lo, hi = v.min(0), v.max(0)
        bounds.append((lo, hi))
        axis = m.placement[:3, 2] @ frame[:3, :3]
        features.append(
            [
                *(float(t == m.kind) for t in TYPES),
                *((hi + lo) / 2),
                *(hi - lo),
                m.volume ** (1 / 3),
                *axis,
            ]
        )
    x = np.array(features)
    lo, hi = np.array(bounds).transpose(1, 0, 2)
    edges, attrs = [], []
    # One row at a time bounds scratch memory even on building imports.
    for i in range(len(x)):
        gap = np.linalg.norm(np.maximum(0, np.maximum(lo[i] - hi, lo - hi[i])), axis=1)
        for j in np.flatnonzero(gap <= threshold + 1e-9):
            if i == j:
                continue
            delta = x[j, 5:8] - x[i, 5:8]
            d = np.linalg.norm(delta)
            edges.append([i, j])
            attrs.append([gap[j], d, *(delta / max(d, 1e-12)), np.dot(x[i, 12:], x[j, 12:])])
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_attr=torch.tensor(np.asarray(attrs), dtype=torch.float32).reshape(-1, 6),
    )


def inspect(path):
    model = ios.open(str(path))
    meshes, issues = extract(model)
    g = graph(meshes, local=False) if meshes else None
    return dict(
        schema=model.schema,
        selected=len(meshes) + len(issues),
        accepted=len(meshes),
        accepted_types=dict(Counter(m.kind for m in meshes)),
        frame="world",
        directed_edges=g.num_edges if g else 0,
        issues=dict(Counter(x["reason"] for x in issues)),
        failed_elements=issues,
    )


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(inspect(sys.argv[1]), allow_nan=False, indent=2))
