"""Offline inspection of the evaluated fixed gallery. No model deserialization."""

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from data.build_dataset import designs, make_ifc, sample
from model.criteria import evaluate_geometric_fit, observed

ROOT = Path(__file__).resolve().parents[1]
COLORS = dict(
    IfcBeam="#13888a", IfcColumn="#496681", IfcPlate="#ed9228", IfcMechanicalFastener="#ba403d"
)


def view(meshes, g, network=False):
    fig = go.Figure()
    if network:
        xyz = g.x[:, 5:8].numpy()
        endpoints = []
        for a, b in g.edge_index.T.tolist():
            if a < b:
                endpoints.extend([xyz[a], xyz[b], [None] * 3])
        x, y, z = zip(*endpoints)
        fig.add_scatter3d(
            x=x, y=y, z=z, mode="lines", line=dict(color="#8399ad", width=3), hoverinfo="skip"
        )
        fig.add_scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            hovertext=[f"{i} · {m.kind}" for i, m in enumerate(meshes)],
            hoverinfo="text",
            textposition="top center",
            marker=dict(size=8, color=[COLORS[m.kind] for m in meshes]),
        )
    else:
        for i, m in enumerate(meshes):
            v, f = m.vertices, m.faces
            fig.add_mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=f[:, 0],
                j=f[:, 1],
                k=f[:, 2],
                flatshading=True,
                color=COLORS[m.kind],
                name=f"{i} · {m.kind}",
                hoverinfo="name",
                lighting=dict(ambient=0.56, diffuse=0.88, specular=0.24, roughness=0.65),
            )
    axis = dict(visible=False)
    fig.update_layout(
        height=332,
        paper_bgcolor="#f1f5f8",
        showlegend=False,
        margin=dict(l=0, t=0, b=0, r=0),
        scene=dict(
            aspectmode="data",
            camera=dict(eye=dict(x=1.22, y=0.84, z=0.65), projection=dict(type="orthographic")),
            xaxis=axis,
            yaxis=axis,
            zaxis=axis,
        ),
    )
    return fig


def main():
    st.set_page_config(page_title="TopoJoint · Retrieval study", layout="wide")
    st.markdown(
        """<style>
    .block-container {padding-top:3rem;padding-bottom:2rem;max-width:1550px}
    h1 {font-size:2rem!important;letter-spacing:-.04em;padding:0 0 .4rem!important}
    h2 {font-size:1.24rem!important;letter-spacing:-.02em}
    div[data-testid="stMetricValue"] {font-size:1.75rem;font-weight:600;letter-spacing:-.025em}
    div[data-testid="stMetric"] {border-top:2px solid #96bbbe;padding-top:6px}
    [data-testid="stSidebar"] h2 {font-size:1.24rem!important}
    </style>""",
        unsafe_allow_html=True,
    )
    rankings = json.loads((ROOT / "evidence/rankings.json").read_text())
    results = json.loads((ROOT / "evidence/results.json").read_text())
    queries = designs("test")
    library = designs("gallery")
    with st.sidebar:
        st.header("TopoJoint")
        st.caption("IFC4   /   CONNECTION RETRIEVAL")
        idx = st.selectbox(
            "Query assembly",
            range(len(queries)),
            index=35,
            format_func=lambda i: (
                f"Q{i:03d}   ·   {queries[i].angle:+}°   ·   {2 * queries[i].rows} bolts"
            ),
        )
        method = st.selectbox(
            "Ranking method",
            ["Constraints", "Geometry", "Properties", "Graph statistics", "MLP", "GINE"],
        )
        rank = st.radio("Inspect rank", range(1, 6), horizontal=True)
        st.divider()
        st.markdown("**Study scope**")
        st.caption(
            "120 held-out assemblies against 336 candidates. Rankings are saved from the benchmark. Learned results here use seed 13."
        )
        st.caption(
            "The screen checks a synthetic rule. It cannot certify structural capacity or fabrication."
        )
        st.download_button(
            "Download query IFC", make_ifc(queries[idx]).to_string(), file_name=f"Q{idx:03d}.ifc"
        )
    rows = rankings[method][idx]
    key = rows[rank - 1]["index"]
    q, c = queries[idx], library[key]
    qm, qg = sample(q)
    cm, cg = sample(c)
    fit = evaluate_geometric_fit(observed(qg), observed(cg))
    st.title("Connection similarity")
    st.caption(
        "IFC GEOMETRY    /    Column in blue   ·   Beam in teal   ·   Plate in amber   ·   Bolt shafts in red"
    )
    for col, (label, value) in zip(
        st.columns(4),
        [
            ("Query nodes", qg.num_nodes),
            ("Directed edges", qg.num_edges),
            ("Skew difference", f"{fit['angle_delta_deg']:.1f}°"),
            ("Plate height difference", f"{fit['height_delta_mm']:.0f} mm"),
        ],
    ):
        col.metric(label, value)
    for n, (col, title, meshes, g, subtitle) in enumerate(
        zip(
            st.columns(3),
            [f"Query   /   Q{idx:03d}", f"Rank {rank}   /   G{key:03d}", "Spatial proximity"],
            [qm, cm, qm],
            [qg, cg, qg],
            [
                f"{q.angle:+}°  ·  {q.plates} plate{'s' if q.plates > 1 else ''}  ·  {q.rows * 2} bolts",
                f"{c.angle:+}°  ·  {c.plates} plate{'s' if c.plates > 1 else ''}  ·  {c.rows * 2} bolts",
                "Query graph  ·  45 mm box gap",
            ],
        )
    ):
        with col:
            st.markdown(f"**{title}**")
            st.plotly_chart(
                view(meshes, g, n == 2), key=f"plot{n}", config={"displayModeBar": False}
            )
            st.caption(subtitle)
    (st.success if fit["passed"] else st.error)(
        fit["status"] + "  ·  Plate count, bolt count, extension, yaw and plate height only."
    )
    ranking, metrics, features = st.tabs(
        ["Candidates", "Benchmark & failures", "Node & edge attributes"]
    )
    with ranking:
        st.caption(
            "Binary constraint score, negative Euclidean distance or cosine similarity. Compare ranks within each method."
        )
        st.dataframe(
            [
                {
                    "Rank": r,
                    "Candidate": f"G{item['index']:03d}",
                    "Score": round(item["score"], 6),
                    "Screen": evaluate_geometric_fit(q.labels(), library[item["index"]].labels())[
                        "status"
                    ],
                    "Yaw (°)": library[item["index"]].angle,
                    "Plate height (mm)": round(1000 * library[item["index"]].plate_height),
                }
                for r, item in enumerate(rows, 1)
            ],
            hide_index=True,
        )
    with metrics:
        st.dataframe(
            [
                dict(
                    Method=name,
                    **{
                        k: round(row["test"][k]["mean"], 4)
                        for k in ("Hit@1", "Recall@5", "Precision@5", "MRR", "MAP")
                    },
                )
                for name, row in results["summary"].items()
            ],
            hide_index=True,
        )
        st.caption(
            "Three training seeds. Deterministic methods run once. Identical relevance rule for all methods. Query Q000 is a GINE rank-one failure at seed 13."
        )
        st.json(results["runs"][method][0]["failures"])
    with features:
        st.dataframe(
            [
                dict(
                    node=i,
                    kind=m.kind,
                    GlobalId=m.guid,
                    volume_m3=m.volume,
                    **dict(
                        zip(
                            ["x", "y", "z", "dx", "dy", "dz", "cube root volume", "ax", "ay", "az"],
                            qg.x[i, 5:].tolist(),
                        )
                    ),
                )
                for i, m in enumerate(qm)
            ],
            hide_index=True,
        )
        st.dataframe(
            [
                dict(
                    source=a,
                    target=b,
                    **dict(zip(["gap", "distance", "ux", "uy", "uz", "axis cosine"], attr)),
                )
                for (a, b), attr in zip(qg.edge_index.T.tolist(), qg.edge_attr.tolist())
            ],
            hide_index=True,
        )


if __name__ == "__main__":
    main()
