import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool
from torch_geometric.loader import DataLoader


class TopoJointGINE(nn.Module):
    """شبکه گراف با پشتیبانی از ویژگی‌های تماس یال (Edge Attributes) برای بازنمایی اتصالات فولادی"""
    def __init__(self, in_node_dim=11, in_edge_dim=6, hidden_dim=64, emb_dim=32):
        super().__init__()
        self.node_enc = nn.Linear(in_node_dim, hidden_dim)
        self.edge_enc = nn.Linear(in_edge_dim, hidden_dim)

        mlp1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        mlp2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

        self.conv1 = GINEConv(mlp1, train_eps=True)
        self.conv2 = GINEConv(mlp2, train_eps=True)
        self.proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        h = F.relu(self.node_enc(x))
        if edge_index.numel() > 0:
            e = F.relu(self.edge_enc(edge_attr))
            h = F.relu(self.conv1(h, edge_index, e))
            h = F.relu(self.conv2(h, edge_index, e))
        g = global_mean_pool(h, batch)
        z = F.normalize(self.proj(g), p=2, dim=-1)
        return z


def is_geometrically_reusable(query_meta: dict, cand_meta: dict) -> bool:
    """
    قید سازگاری هندسی (Geometric Fit Criterion):
    علاوه بر تطابق پیکربندی اتصال، ورق اتصال نباید از ارتفاع آزاد جان تیر بزرگ‌تر باشد
    و اختلاف زاویه اتصال در محدوده قابل انطباق کارگاهی (±10 درجه) باشد.
    """
    same_topology = (query_meta["config_idx"] == cand_meta["config_idx"])
    angle_ok = abs(query_meta["skew_deg"] - cand_meta["skew_deg"]) <= 10.0

    # بررسی عدم تداخل ورق با بال تیر در اتصالات جانی (Fin Plate / Angle Cleat)
    if query_meta["config_name"] in ["fin_plate_web", "single_angle_web"]:
        fits_in_web = cand_meta["plate_height_m"] <= (query_meta["clear_web_height_m"] + 0.005)
    else:
        fits_in_web = abs(cand_meta["plate_height_m"] - query_meta["beam_height_m"]) <= 0.11

    return bool(same_topology and angle_ok and fits_in_web)


def sample_triplets(graphs, meta_list, num_triplets=1200):
    """ساخت سه‌تایی‌های (Anchor, Positive, Hard Negative) برای آموزش Contrastive"""
    triplets = []
    n = len(graphs)
    for _ in range(num_triplets):
        a_idx = random.randrange(n)
        a_meta = meta_list[a_idx]

        # Positive: نمونه‌ای با توپولوژی و سازگاری هندسی معتبر
        pos_candidates = [
            i for i in range(n)
            if i != a_idx and is_geometrically_reusable(a_meta, meta_list[i])
        ]
        # Hard Negative: پیکربندی متفاوت اما وزن کل نزدیک به Anchor (برای شکست دادن روش‌های سنتی)
        neg_candidates = [
            i for i in range(n)
            if meta_list[i]["config_idx"] != a_meta["config_idx"]
            and abs(meta_list[i]["total_weight_kg"] - a_meta["total_weight_kg"]) < 15.0
        ]
        if not neg_candidates:
            neg_candidates = [i for i in range(n) if meta_list[i]["config_idx"] != a_meta["config_idx"]]

        if pos_candidates and neg_candidates:
            p_idx = random.choice(pos_candidates)
            n_idx = random.choice(neg_candidates)
            triplets.append((graphs[a_idx], graphs[p_idx], graphs[n_idx]))
    return triplets


def compute_metrics(ranked_lists, ground_truth_sets):
    """محاسبه Recall@1, Recall@3, Recall@5 و MRR"""
    r1, r3, r5, mrr = [], [], [], []
    for preds, gt in zip(ranked_lists, ground_truth_sets):
        if not gt:
            continue
        r1.append(1.0 if preds[0] in gt else 0.0)
        r3.append(1.0 if any(p in gt for p in preds[:3]) else 0.0)
        r5.append(1.0 if any(p in gt for p in preds[:5]) else 0.0)
        rr = 0.0
        for rank, p in enumerate(preds, start=1):
            if p in gt:
                rr = 1.0 / rank
                break
        mrr.append(rr)
    return {
        "Recall@1": round(float(np.mean(r1)) * 100, 1),
        "Recall@3": round(float(np.mean(r3)) * 100, 1),
        "Recall@5": round(float(np.mean(r5)) * 100, 1),
        "MRR": round(float(np.mean(mrr)), 3),
    }


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    graphs = torch.load("data/processed/steel_joints_v2.pt" if os.path.exists("data/processed/steel_joints_v2.pt") else "data/processed/steel_joints_final.pt", weights_only=False)
    with open("data/processed/metadata_final.json") as f:
        meta_list = json.load(f)

    # تقسیم منصفانه: 180 نمونه برای آموزش و کتابخانه مرجع، 60 نمونه دیده‌نشده برای تست
    indices = list(range(len(graphs)))
    random.shuffle(indices)
    lib_idx = indices[:180]
    test_idx = indices[180:]

    lib_graphs = [graphs[i] for i in lib_idx]
    lib_meta = [meta_list[i] for i in lib_idx]
    test_graphs = [graphs[i] for i in test_idx]
    test_meta = [meta_list[i] for i in test_idx]

    # 1. آموزش GINEConv روی داده‌های کتابخانه
    model = TopoJointGINE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.TripletMarginLoss(margin=0.35)

    triplets = sample_triplets(lib_graphs, lib_meta, num_triplets=1500)
    print(f"Training GINEConv on {len(triplets)} geometric triplets...")

    model.train()
    batch_size = 32
    for epoch in range(1, 36):
        random.shuffle(triplets)
        total_loss = 0.0
        for i in range(0, len(triplets), batch_size):
            chunk = triplets[i:i + batch_size]
            a_loader = next(iter(DataLoader([t[0] for t in chunk], batch_size=len(chunk))))
            p_loader = next(iter(DataLoader([t[1] for t in chunk], batch_size=len(chunk))))
            n_loader = next(iter(DataLoader([t[2] for t in chunk], batch_size=len(chunk))))

            optimizer.zero_grad()
            za = model(a_loader.x, a_loader.edge_index, a_loader.edge_attr, a_loader.batch)
            zp = model(p_loader.x, p_loader.edge_index, p_loader.edge_attr, p_loader.batch)
            zn = model(n_loader.x, n_loader.edge_index, n_loader.edge_attr, n_loader.batch)

            loss = criterion(za, zp, zn)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d} | Triplet Loss: {total_loss / (len(triplets)/batch_size):.4f}")

    # 2. استخراج بردارهای کتابخانه و تست
    model.eval()
    with torch.no_grad():
        lib_batch = next(iter(DataLoader(lib_graphs, batch_size=len(lib_graphs))))
        test_batch = next(iter(DataLoader(test_graphs, batch_size=len(test_graphs))))
        lib_embs = model(lib_batch.x, lib_batch.edge_index, lib_batch.edge_attr, lib_batch.batch).numpy()
        test_embs = model(test_batch.x, test_batch.edge_index, test_batch.edge_attr, test_batch.batch).numpy()

    # 3. بنچمارک منصفانه بین 3 روش (هر سه روش با فیلتر هندسی یکسان ارزیابی می‌شوند)
    def get_prop_vec(m):
        return np.array([
            m["total_weight_kg"] / 100.0,
            m["total_volume_m3"] * 100.0,
            m["beam_height_m"] * 10.0,
            m["plate_thickness_m"] * 100.0
        ])

    def get_graph_stats_vec(g, m):
        # شمارش گره‌ها، تعداد یال‌های تماس و حجم کل (بدون یادگیری فضایی)
        node_counts = g.x[:, :4].sum(dim=0).numpy()
        return np.concatenate([node_counts, [g.edge_index.shape[1] / 10.0, m["total_volume_m3"] * 100.0]])

    lib_props = np.array([get_prop_vec(m) for m in lib_meta])
    lib_stats = np.array([get_graph_stats_vec(g, m) for g, m in zip(lib_graphs, lib_meta)])

    gt_sets = []
    ranks_prop, ranks_stats, ranks_gnn = [], [], []

    for idx_q, q_meta in enumerate(test_meta):
        gt = {j for j, c_meta in enumerate(lib_meta) if is_geometrically_reusable(q_meta, c_meta)}
        gt_sets.append(gt)

        # روش 1: Property-Based Similarity
        q_p = get_prop_vec(q_meta)
        d_prop = np.linalg.norm(lib_props - q_p, axis=1)
        ranks_prop.append(np.argsort(d_prop).tolist())

        # روش 2: Node/Edge Count + Volume Stats (بدون GNN)
        q_s = get_graph_stats_vec(test_graphs[idx_q], q_meta)
        d_stats = np.linalg.norm(lib_stats - q_s, axis=1)
        ranks_stats.append(np.argsort(d_stats).tolist())

        # روش 3: TopoJoint GINEConv (شباهت کسینوسی)
        sims = lib_embs @ test_embs[idx_q]
        ranks_gnn.append(np.argsort(-sims).tolist())

    results = {
        "Property-Based Matching (Weight/Volume/Dims)": compute_metrics(ranks_prop, gt_sets),
        "Graph Statistics Baseline (Counts + Volume)": compute_metrics(ranks_stats, gt_sets),
        "TopoJoint GINEConv (Learned Contact Topology)": compute_metrics(ranks_gnn, gt_sets),
    }

    print("\n=== Fair Benchmark on Unseen Test Joints (n=60) ===")
    for method, scores in results.items():
        print(f"{method:48s} -> {scores}")

    # ذخیره مدل و ایمبدینگ کل دیتاست برای رابط 3D
    with torch.no_grad():
        all_batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
        all_embs = model(all_batch.x, all_batch.edge_index, all_batch.edge_attr, all_batch.batch).numpy()

    torch.save(model.state_dict(), "model/topojoint_gine.pt")
    np.save("data/processed/all_embeddings.npy", all_embs)
    with open("model/benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved trained GINEConv weights & benchmark results!")
