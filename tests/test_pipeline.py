import json
from itertools import combinations
from pathlib import Path

import ifcopenshell as ios
import ifcopenshell.validate as va
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from torch_geometric.data import Batch

from benchmarks.run_eval import permute, threshold, truth_sets
from data.build_dataset import designs, make_ifc, sample
from data.geometry import extract, graph, mesh_volume
from model.criteria import compute_metrics, evaluate_geometric_fit, observed, relevance
from model.train_and_eval import TopoJointGINE, encode, train, triplets


def test_real_step_roundtrip(tmp_path):
    j = designs("test")[11]
    path = tmp_path / "sample.ifc"
    make_ifc(j).write(str(path))
    f = ios.open(str(path))
    logger = va.json_logger()
    va.validate(f, logger, express_rules=True)
    assert not logger.statements
    assert len(f.by_type("IfcMechanicalFastener")) == 6
    assert len(f.by_type("IfcBuildingElement")) == 4
    m, issues = extract(f)
    assert not issues and len(m) == 10 and len(set(x.guid for x in m)) == 10
    for bolt in [x for x in m if x.kind == "IfcMechanicalFastener"]:
        assert np.allclose(bolt.placement[:3, 2], [0, 1, 0])
        assert bolt.vertices[:, 1].min() < 0.105 and bolt.vertices[:, 1].max() > 0.129
        assert bolt.volume == pytest.approx(np.pi * 0.009**2 * 0.058, rel=0.04)
    g = graph(m)
    assert g.x.shape == (10, 15)
    assert g.x[:, :5].sum(0).tolist() == [1, 1, 2, 6, 0]
    assert g.edge_attr.shape == (g.num_edges, 6) and g.num_edges > 0
    pairs = g.edge_index.T.tolist()
    for i, (a, b) in enumerate(pairs):
        rev = pairs.index([b, a])
        assert torch.allclose(g.edge_attr[i, 2:5], -g.edge_attr[rev, 2:5])
        assert 0 <= g.edge_attr[i, 0] <= 0.045001
        assert torch.allclose(g.edge_attr[i, 1], (g.x[a, 5:8] - g.x[b, 5:8]).norm(), atol=1e-6)
    assert observed(g)["skew_deg"] == pytest.approx(-14)


def test_historical_fastener_extraction():
    f = ios.open(str(next(Path("data/ifc_samples").glob("joint_0000*.ifc"))))
    m, errors = extract(f)
    assert not errors and len(m) == 4 and graph(m).x[:, 3].sum() == 1


def test_identity_and_missing_representation():
    f = make_ifc(designs("test")[1])
    f.by_type("IfcBeam")[0].Representation = None
    a, b = f.by_type("IfcPlate")
    a.GlobalId = b.GlobalId
    _, errors = extract(f)
    assert len(errors) == 3
    assert any("representation" in x["reason"] for x in errors)
    assert sum("GlobalId" in x["reason"] for x in errors) == 2
    with pytest.raises(ValueError):
        mesh_volume(np.zeros((4, 3)), np.zeros((4, 3), dtype=int))


def test_rigid_units_and_mesh():
    j = designs("test")[9]
    m, g = sample(j)
    moved, h = sample(
        j,
        offset=(2, 3, 4),
        rotation=Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix(),
        millimetres=True,
    )
    assert not np.allclose(m[0].vertices, moved[0].vertices)
    assert torch.allclose(g.x, h.x, atol=1e-6)
    assert torch.equal(g.edge_index, h.edge_index)
    assert torch.allclose(g.edge_attr, h.edge_attr, atol=1e-5)
    fine, z = sample(j, deflection=0.00002)
    assert sum(len(x.faces) for x in fine) > sum(len(x.faces) for x in m)
    assert torch.allclose(g.x, z.x, atol=0.001)
    with pytest.raises(ValueError, match="one reference"):
        graph([x for x in m if x.kind != "IfcColumn"])


@pytest.mark.parametrize("mode", ["MLP", "GINE"])
def test_network_independent_of_order(mode):
    meshes, g = sample(designs("test")[7])
    h = graph(list(reversed(meshes)))
    net = TopoJointGINE(mode=mode)
    z = encode(net, Batch.from_data_list([g, h, permute(g)]))
    assert z.shape == (3, 16)
    assert torch.allclose(z.norm(dim=1), torch.ones(3))
    assert torch.allclose(z, z[0].expand_as(z), atol=1e-6)


def test_metrics_by_hand():
    result = compute_metrics([[1, 2, 0], [1, 0, 2], [2, 1, 0]], [{0, 1}, {0}, set()], ks=(1, 2))
    assert result["answerable"] == 2 and result["no_match"] == 1 and result["coverage"] == 2 / 3
    assert result["Hit@1"] == 0.5 and result["Recall@1"] == 0.25 and result["Precision@2"] == 0.5
    assert result["MRR"] == 0.75 and result["MAP"] == pytest.approx(((1 + 2 / 3) / 2 + 0.5) / 2)
    assert compute_metrics([[]], [set()])["ranking"] is None
    assert threshold(np.array([1.0, 1]), np.array([0.0, 0])) == 1


def test_group_separation_ood_and_rule():
    specs = {
        k: designs(k)
        for k in [
            "train",
            "validation",
            "test",
            "gallery",
            "calibration",
            "absent",
            "angle",
            "angle_gallery",
            "topology",
            "topology_gallery",
        ]
    }
    for a, b in combinations(["train", "validation", "test", "gallery"], 2):
        for field in ("length", "height"):
            assert not {getattr(j, field) for j in specs[a]} & {getattr(j, field) for j in specs[b]}
    truth = truth_sets(specs)
    assert all(truth["angle"]) and all(truth["topology"]) and not any(truth["absent"])
    assert len(set(specs["train"])) == len(specs["train"])
    assert observed(sample(specs["angle"][0])[1])["skew_deg"] == pytest.approx(-34)
    assert observed(sample(specs["topology"][0])[1])["bolts"] == 8
    for i in [0, 5, 20, 119]:
        q = observed(sample(specs["test"][i])[1])
        for k in [0, 1, 85, 200, 335]:
            c = observed(sample(specs["gallery"][k])[1])
            assert evaluate_geometric_fit(q, c)["passed"] == (k in truth["test"][i])


def test_small_training_is_repeatable():
    joints = designs("train")[:2] + designs("train")[12:14]
    gs = [sample(s)[1] for s in joints]
    assert relevance(joints, joints)[0] == {0, 2}
    triples = triplets(joints, 13, 2)
    a, b = [train(gs, "GINE", 13, triples) for _ in range(2)]
    assert torch.equal(encode(a, Batch.from_data_list(gs)), encode(b, Batch.from_data_list(gs)))


def test_result_integrity():
    for path in [*Path("model").glob("*.json"), *Path("evidence").glob("*.json")]:
        json.loads(path.read_text(), parse_constant=lambda x: pytest.fail(x))
    ranks = json.loads(Path("evidence/rankings.json").read_text())
    assert len(ranks) == 6 and all(len(r) == 120 for r in ranks.values())
    assert all(r[0]["score"] == 1 for r in ranks["Constraints"])
