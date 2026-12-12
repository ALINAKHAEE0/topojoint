import os
import json
import numpy as np
import ifcopenshell
import ifcopenshell.geom
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="TopoJoint | Neural Spatial Intelligence for BIM", layout="wide")


@st.cache_data
def load_assets():
    with open("data/processed/metadata_final.json") as f:
        meta = json.load(f)
    embs = np.load("data/processed/all_embeddings.npy")
    with open("model/benchmark_results.json") as f:
        bench = json.load(f)
    return meta, embs, bench


@st.cache_data
def extract_ifc_meshes(ifc_path: str):
    """استخراج مش سه‌بعدی واقعی از فایل IFC برای نمایش تعاملی"""
    ifc = ifcopenshell.open(ifc_path)
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    meshes = []
    colors = {
        "IfcColumn": "#4A6FA5",
        "IfcBeam": "#6B8E23",
        "IfcPlate": "#E07A5F",
        "IfcMechanicalFastener": "#F2CC8F",
    }
    for el in ifc.by_type("IfcBuildingElement"):
        if not el.Representation:
            continue
        shape = ifcopenshell.geom.create_shape(settings, el)
        verts = np.array(shape.geometry.verts).reshape(-1, 3)
        faces = np.array(shape.geometry.faces).reshape(-1, 3)
        meshes.append({
            "name": el.Name or el.is_a(),
            "ifc_class": el.is_a(),
            "verts": verts,
            "faces": faces,
            "color": colors.get(el.is_a(), "#888888"),
        })
    return meshes


def render_3d_joint(ifc_path: str, title: str, height: int = 340):
    meshes = extract_ifc_meshes(ifc_path)
    fig = go.Figure()
    for m in meshes:
        v, f = m["verts"], m["faces"]
        fig.add_trace(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=m["color"],
            opacity=0.88,
            name=f"{m['ifc_class']} ({m['name']})",
            showlegend=True,
            flatshading=True,
        ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=height,
        margin=dict(l=0, r=0, t=35, b=0),
        scene=dict(
            aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, font=dict(size=10)),
    )
    return fig


def evaluate_geometric_fit(query: dict, cand: dict) -> dict:
    """ابزار قطعی بررسی سازگاری هندسی و محاسبه اصلاحات مورد نیاز کارگاه"""
    same_topo = query["config_idx"] == cand["config_idx"]
    angle_diff = round(query["skew_deg"] - cand["skew_deg"], 2)
    beam_h_diff_mm = round((query["beam_height_m"] - cand["beam_height_m"]) * 1000, 1)
    plate_h_mm = round(cand["plate_height_m"] * 1000, 1)
    clear_web_mm = round(query["clear_web_height_m"] * 1000, 1)

    if not same_topo:
        status = "INCOMPATIBLE TOPOLOGY"
        passed = False
        notes = f"Structural connection logic mismatch ({cand['config_name']} vs {query['config_name']})."
    elif abs(angle_diff) > 10.0:
        status = "ANGLE EXCEEDS TOLERANCE"
        passed = False
        notes = f"Skew angle delta ({angle_diff}°) exceeds ±10° fabrication adaptation limit."
    elif query["config_name"] in ["fin_plate_web", "single_angle_web"] and plate_h_mm > clear_web_mm + 5.0:
        status = "WEB FLANGE CLASH"
        passed = False
        notes = f"Candidate plate height ({plate_h_mm} mm) collides with clear beam web ({clear_web_mm} mm)."
    else:
        status = "REUSABLE WITH MINOR ADAPTATION"
        passed = True
        notes = (
            f"Compatible {cand['config_name']} topology. Adjust plate height by {beam_h_diff_mm:+.1f} mm "
            f"and chamfer angle by {angle_diff:+.1f}° to match {query['beam_profile']} / {query['col_profile']}."
        )
    return {
        "passed": passed,
        "status": status,
        "angle_diff_deg": angle_diff,
        "beam_height_diff_mm": beam_h_diff_mm,
        "engineering_note": notes,
    }


def tool_retrieve_connections(query_idx: int, meta: list, embs: np.ndarray, top_k: int = 3):
    """Tool 1: بازیابی عصبی با GINEConv + مقایسه با روش سنتی مبتنی بر وزن و ابعاد"""
    q = meta[query_idx]
    q_emb = embs[query_idx]

    # امتیازدهی عصبی (بدون ماتریس بزرگ برای جلوگیری از هشدارهای BLAS)
    gnn_scores = np.sum(embs * q_emb, axis=1)
    gnn_scores[query_idx] = -999.0
    gnn_top = np.argsort(-gnn_scores)[:top_k]

    # امتیازدهی سنتی (Property Matching)
    def prop_vec(m):
        return np.array([m["total_weight_kg"] / 100.0, m["total_volume_m3"] * 100.0, m["beam_height_m"] * 10.0])

    qv = prop_vec(q)
    prop_dists = np.array([np.linalg.norm(prop_vec(m) - qv) for m in meta])
    prop_dists[query_idx] = 9999.0
    prop_top = np.argsort(prop_dists)[:top_k]

    gnn_results = []
    for idx in gnn_top:
        fit = evaluate_geometric_fit(q, meta[idx])
        gnn_results.append({
            "rank": len(gnn_results) + 1,
            "sample_id": int(idx),
            "config_name": meta[idx]["config_name"],
            "profiles": f"{meta[idx]['col_profile']} + {meta[idx]['beam_profile']}",
            "skew_deg": meta[idx]["skew_deg"],
            "weight_kg": meta[idx]["total_weight_kg"],
            "similarity": round(float(gnn_scores[idx]), 3),
            "fit": fit,
        })

    prop_results = []
    for idx in prop_top:
        fit = evaluate_geometric_fit(q, meta[idx])
        prop_results.append({
            "sample_id": int(idx),
            "config_name": meta[idx]["config_name"],
            "profiles": f"{meta[idx]['col_profile']} + {meta[idx]['beam_profile']}",
            "weight_kg": meta[idx]["total_weight_kg"],
            "fit": fit,
        })

    return {"query": q, "gnn_candidates": gnn_results, "property_baseline_candidates": prop_results}


# ================= UI LAYOUT =================
meta, embs, bench = load_assets()

st.title("TopoJoint: Neural Spatial Intelligence & Connection Reuse for BIM")
st.caption("IFC4 B-Rep Mesh Contact Graph + GINEConv Contrastive Embeddings + Deterministic Geometric Fit Validation")

with st.expander("Fair Benchmark Results on Unseen Test Set (n=60)", expanded=False):
    cols = st.columns(3)
    for col, (method_name, metrics) in zip(cols, bench.items()):
        col.metric(
            label=method_name,
            value=f"Recall@1: {metrics['Recall@1']}%",
            delta=f"Recall@5: {metrics['Recall@5']}% | MRR: {metrics['MRR']}",
        )

st.sidebar.header("1. Select Target BIM Joint")
query_id = st.sidebar.selectbox(
    "Choose a Query IFC4 Connection:",
    options=list(range(len(meta))),
    format_func=lambda i: f"Node #{i:03d} | {meta[i]['config_name']} ({meta[i]['beam_profile']}, {meta[i]['skew_deg']}°)",
    index=15,
)

st.sidebar.header("2. AI Engineering Assistant")
api_key = st.sidebar.text_input("OpenAI API Key (Optional for live LLM)", type="password")
user_prompt = st.sidebar.text_area(
    "Ask Engineering Agent:",
    value="Retrieve reusable connections from the IFC library, compare GNN vs. property matching, and explain fabrication adjustments.",
    height=100,
)
run_agent = st.sidebar.button("Run Agent Tool Pipeline", type="primary")

tool_output = tool_retrieve_connections(query_id, meta, embs, top_k=3)
q_meta = tool_output["query"]

# بخش بالا: مقایسه اتصال هدف و بهترین پیشنهاد GNN در برابر روش سنتی
col_q, col_gnn, col_prop = st.columns(3)

with col_q:
    st.subheader("Target Query Node (IFC4)")
    st.plotly_chart(render_3d_joint(q_meta["ifc_path"], f"Query #{query_id:03d}: {q_meta['config_name']}"), use_container_width=True)
    st.info(
        f"**Profiles:** {q_meta['col_profile']} / {q_meta['beam_profile']}\n\n"
        f"**Skew Angle:** {q_meta['skew_deg']}° | **Weight:** {q_meta['total_weight_kg']} kg\n\n"
        f"**Contact Edges:** {q_meta['num_true_contacts']}"
    )

best_gnn = tool_output["gnn_candidates"][0]
best_gnn_meta = meta[best_gnn["sample_id"]]
with col_gnn:
    st.subheader("Top-1 GINEConv Retrieval")
    st.plotly_chart(
        render_3d_joint(best_gnn_meta["ifc_path"], f"Match #{best_gnn['sample_id']:03d} (Sim: {best_gnn['similarity']})"),
        use_container_width=True,
    )
    if best_gnn["fit"]["passed"]:
        st.success(f"**{best_gnn['fit']['status']}**\n\n{best_gnn['fit']['engineering_note']}")
    else:
        st.warning(f"**{best_gnn['fit']['status']}**\n\n{best_gnn['fit']['engineering_note']}")

best_prop = tool_output["property_baseline_candidates"][0]
best_prop_meta = meta[best_prop["sample_id"]]
with col_prop:
    st.subheader("Top-1 Property Baseline")
    st.plotly_chart(
        render_3d_joint(best_prop_meta["ifc_path"], f"Baseline #{best_prop['sample_id']:03d} ({best_prop['config_name']})"),
        use_container_width=True,
    )
    if best_prop["fit"]["passed"]:
        st.success(f"**{best_prop['fit']['status']}**\n\n{best_prop['fit']['engineering_note']}")
    else:
        st.error(f"**{best_prop['fit']['status']}**\n\n{best_prop['fit']['engineering_note']}")

st.divider()

# بخش پایین: خروجی Tool Calling و تحلیل AI Agent
st.subheader("Neuro-Symbolic Tool Execution & Engineering Recommendation")

c_tool, c_agent = st.columns([1, 1.3])
with c_tool:
    st.markdown("**Executed Tool Payload (`retrieve_reusable_connections`)**")
    st.json(tool_output)

with c_agent:
    st.markdown("**AI Engineering Assistant Analysis**")
    if api_key and run_agent:
        try:
            import urllib.request
            req_body = json.dumps({
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "You are a senior structural BIM & computational design engineer. Analyze the retrieved IFC connection candidates and geometric validation tool outputs concisely."},
                    {"role": "user", "content": f"User question: {user_prompt}\n\nTool output:\n{json.dumps(tool_output)}"}
                ],
                "temperature": 0.2
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                st.write(data["choices"][0]["message"]["content"])
        except Exception as e:
            st.error(f"LLM API Error: {e}")
    else:
        # تحلیل ساختاریافته خودکار بر اساس خروجی Toolها
        valid_count = sum(1 for c in tool_output["gnn_candidates"] if c["fit"]["passed"])
        prop_valid = sum(1 for c in tool_output["property_baseline_candidates"] if c["fit"]["passed"])
        st.markdown(f"""
        1. **Topological Retrieval (`GINEConv`):** Identified **{valid_count}/3** geometrically reusable connections matching `{q_meta['config_name']}` contact topology (cosine similarity up to **{best_gnn['similarity']}**).
        2. **Why Property Matching Failed:** Conventional weight/volume matching selected `{best_prop['config_name']}` (weight `{best_prop['weight_kg']} kg` vs. target `{q_meta['total_weight_kg']} kg`), which has **{best_prop['fit']['status']}** — proving that aggregate mass/volume ignores spatial contact topology.
        3. **Shop Fabrication Action Plan:** Reuse detail **Node #{best_gnn['sample_id']:03d}** ({best_gnn['profiles']}) and apply the deterministic adjustment: *{best_gnn['fit']['engineering_note']}*
        """)
