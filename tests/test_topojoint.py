import os, sys, json, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from model.train_and_eval import TopoJointGINE, is_geometrically_reusable
from app.demo import evaluate_geometric_fit

def test_gine_output_shape_and_normalization():
    model = TopoJointGINE(in_node_dim=11, in_edge_dim=6, hidden_dim=32, emb_dim=16)
    x = torch.randn((5, 11))
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    edge_attr = torch.randn((4, 6))
    batch = torch.zeros((5,), dtype=torch.long)
    z = model(x, edge_index, edge_attr, batch)
    assert z.shape == (1, 16)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

def test_geometric_reusability_and_fit_checks():
    q = {"config_idx": 2, "config_name": "fin_plate_web", "skew_deg": 5.0, "beam_height_m": 0.30, "clear_web_height_m": 0.25, "plate_height_m": 0.18, "beam_profile": "IPE300", "col_profile": "HEB200"}
    assert is_geometrically_reusable(q, dict(q, skew_deg=10.0, plate_height_m=0.19)) is True
    assert is_geometrically_reusable(q, dict(q, skew_deg=20.0, plate_height_m=0.19)) is False
    assert evaluate_geometric_fit(q, dict(q, skew_deg=20.0))["status"] == "ANGLE EXCEEDS TOLERANCE"

def test_artifacts_exist():
    assert os.path.exists("model/topojoint_gine.pt")
    assert os.path.exists("model/benchmark_results.json")
    with open("data/processed/metadata_final.json") as f:
        assert len(json.load(f)) == 240
