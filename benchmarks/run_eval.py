import os, sys, json, time, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.loader import DataLoader
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from data.build_dataset import CONFIG_TYPES, generate_joint_ifc, parse_ifc_with_mesh_contact
from model.train_and_eval import TopoJointGINE, is_geometrically_reusable, sample_triplets, compute_metrics

class PooledMLP(nn.Module):
    def __init__(self, in_dim=11, hidden_dim=64, emb_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, emb_dim))
    def forward(self, x, batch):
        ng = int(batch.max().item()) + 1
        pooled = torch.zeros((ng, x.shape[1]), dtype=x.dtype, device=x.device)
        counts = torch.zeros((ng, 1), dtype=x.dtype, device=x.device)
        pooled.index_add_(0, batch, x)
        counts.index_add_(0, batch, torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device))
        return F.normalize(self.net(pooled / counts.clamp(min=1.0)), p=2, dim=-1)

def eval_vecs(q_vecs, l_vecs, t_meta, l_meta):
    gts, ranks = [], []
    for i, qm in enumerate(t_meta):
        gt = {j for j, cm in enumerate(l_meta) if is_geometrically_reusable(qm, cm)}
        gts.append(gt)
        ranks.append(np.argsort(-(l_vecs @ q_vecs[i])).tolist())
    return compute_metrics(ranks, gts)

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    graphs = torch.load("data/processed/steel_joints_final.pt", weights_only=False)
    meta_list = json.load(open("data/processed/metadata_final.json"))
    idx = list(range(len(graphs))); random.shuffle(idx)
    lib_g, lib_m = [graphs[i] for i in idx[:180]], [meta_list[i] for i in idx[:180]]
    test_g, test_m = [graphs[i] for i in idx[180:]], [meta_list[i] for i in idx[180:]]

    mlp = PooledMLP()
    opt = torch.optim.Adam(mlp.parameters(), lr=0.003, weight_decay=1e-4)
    crit = nn.TripletMarginLoss(margin=0.35)
    trips = sample_triplets(lib_g, lib_m, num_triplets=1200)
    mlp.train()
    for _ in range(30):
        random.shuffle(trips)
        for i in range(0, len(trips), 32):
            ch = trips[i:i+32]
            ba = next(iter(DataLoader([t[0] for t in ch], batch_size=len(ch))))
            bp = next(iter(DataLoader([t[1] for t in ch], batch_size=len(ch))))
            bn = next(iter(DataLoader([t[2] for t in ch], batch_size=len(ch))))
            opt.zero_grad()
            loss = crit(mlp(ba.x, ba.batch), mlp(bp.x, bp.batch), mlp(bn.x, bn.batch))
            loss.backward(); opt.step()

    mlp.eval()
    lb_all = next(iter(DataLoader(lib_g, batch_size=len(lib_g))))
    tb_all = next(iter(DataLoader(test_g, batch_size=len(test_g))))
    with torch.no_grad():
        mlp_scores = eval_vecs(mlp(tb_all.x, tb_all.batch).numpy(), mlp(lb_all.x, lb_all.batch).numpy(), test_m, lib_m)

    gnn = TopoJointGINE()
    gnn.load_state_dict(torch.load("model/topojoint_gine.pt", map_location="cpu", weights_only=True))
    gnn.eval()
    with torch.no_grad():
        lib_emb = gnn(lb_all.x, lb_all.edge_index, lb_all.edge_attr, lb_all.batch).numpy()
        test_emb = gnn(tb_all.x, tb_all.edge_index, tb_all.edge_attr, tb_all.batch).numpy()
    gnn_scores = eval_vecs(test_emb, lib_emb, test_m, lib_m)

    # OOD: skew خارج از [-22, +22] و نویز هندسی
    os.makedirs("data/ood_samples", exist_ok=True)
    ood_g, ood_m = [], []
    for k in range(16):
        cfg = k % len(CONFIG_TYPES)
        random.seed(2000 + k); np.random.seed(2000 + k)
        p, m = generate_joint_ifc(8000 + k, cfg, "data/ood_samples")
        m["skew_deg"] = round(random.choice([-36.0, 36.0]) + random.uniform(-2.0, 2.0), 2)
        g, em = parse_ifc_with_mesh_contact(p, m)
        g.x[:, 4:10] += torch.randn_like(g.x[:, 4:10]) * 0.015
        ood_g.append(g); ood_m.append(em)
    ob = next(iter(DataLoader(ood_g, batch_size=len(ood_g))))
    with torch.no_grad():
        ood_scores = eval_vecs(gnn(ob.x, ob.edge_index, ob.edge_attr, ob.batch).numpy(), lib_emb, ood_m, lib_m)

    # Scalability
    scale_rows = []
    for nnodes in [4, 16, 64, 128]:
        x = torch.randn((nnodes, 11))
        x[:, :4] = F.one_hot(torch.arange(nnodes) % 4, num_classes=4).float()
        src = [i for i in range(nnodes) for _ in range(2)]
        dst = [(i + s) % nnodes for i in range(nnodes) for s in (1, 2)]
        ei = torch.tensor([src, dst], dtype=torch.long)
        ea = torch.randn((ei.shape[1], 6))
        b = torch.zeros((nnodes,), dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(20):
                _ = gnn(x, ei, ea, b)
        scale_rows.append({"nodes": nnodes, "edges": int(ei.shape[1]), "ms": round(((time.perf_counter() - t0)/20)*1000, 3)})

    out = {"pooled_mlp_baseline": mlp_scores, "gineconv_test": gnn_scores, "ood_eval": ood_scores, "scalability": scale_rows}
    open("model/engineering_eval.json", "w").write(json.dumps(out, indent=2))
    print("MLP Baseline:", mlp_scores)
    print("GINEConv Test:", gnn_scores)
    print("OOD Eval:", ood_scores)
    print("Scalability:", scale_rows)

if __name__ == "__main__":
    main()
