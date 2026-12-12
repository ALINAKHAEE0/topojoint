# TopoJoint

**Finding reusable steel connections in BIM models by their contact topology.**

When a beam–column joint changes in a model (a new angle, a different beam profile), engineers often redesign a connection that already exists somewhere in their library. TopoJoint turns each steel joint in an IFC4 model into a **contact graph** and learns an embedding of it. A new joint can then be matched against a library of existing connections, and every match is checked with a deterministic geometric-fit rule before it is suggested.

```
IFC4 joint ──► mesh-to-mesh contact graph ──► GINEConv encoder ──► embedding
                                                                    │
library of existing joints ──► embeddings ──► cosine top-k ◄────────┘
                                                  │
                                    geometric fit check (rules)
                                                  │
                                   reusable / not reusable + reason
```

## How it works

**1. Dataset (`data/build_dataset.py`).** The script generates 240 IFC4 beam-to-column joints with IfcOpenShell. It covers four connection types: flush end plate, extended end plate, fin plate, and single angle cleat. It uses HEB columns, IPE beams, random plate thicknesses and a beam skew of ±22°. Every joint is written as a real `.ifc` file (samples in `data/ifc_samples/`).

**2. Contact graph.**
- *Nodes* are the IFC elements (`IfcColumn`, `IfcBeam`, `IfcPlate`, `IfcMechanicalFastener`). Each has 11 features: element type (one-hot), center, dimensions and volume.
- *Edges* are physical contacts, detected mesh-to-mesh using KD-trees on the triangulated geometry. Each edge has 6 features: surface distance, center distance, direction vector and dimension ratio.

**3. Encoder (`model/train_and_eval.py`).** The encoder is two `GINEConv` layers with edge attributes and mean pooling, giving a 32-d L2-normalised embedding. It is trained with a triplet loss. Positives are joints that pass the reuse rule. Hard negatives are joints of a *different* type but *similar total weight*, so that weight alone cannot separate them.

**4. Reuse rule (`is_geometrically_reusable`).** A candidate counts as reusable when three conditions hold:
- it has the same connection type;
- its skew is within ±10° of the query;
- its plate fits the beam (clear web height for web connections, or beam depth for end plates).

## Results

The library is 180 joints, and evaluation uses 60 unseen joints.

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| Property matching (weight, volume, dims) | 33.3 | 60.0 | 66.7 | 0.497 |
| Graph statistics (node/edge counts + volume) | 35.0 | 76.7 | 86.7 | 0.587 |
| **Pooled MLP on node features (no edges)** | **88.3** | 95.0 | **98.3** | **0.921** |
| TopoJoint GINEConv (contact graph) | 85.0 | 95.0 | 95.0 | 0.896 |

The two hand-crafted baselines are not trained. The MLP and the GNN are trained with the same triplet setup.

### What these numbers say, honestly

- Learned embeddings beat hand-crafted similarity by a wide margin.
- **On this dataset the contact edges do not help.** A pooled MLP that never sees the graph structure does as well as the GNN or slightly better. The four connection types can be told apart from the element set and dimensions alone, so the task does not yet *require* topology.
- The out-of-distribution test (skew ±36°) currently returns `NaN`. No library joint satisfies the ±10° rule for those queries, so there is no correct answer to rank. The right behaviour here is to say "no reusable connection exists", and the current evaluation does not measure that yet.

## Limitations

- The data is synthetic: 240 generated joints and 4 connection types.
- Ground truth comes from a hand-written rule, not from engineering decisions.
- Node features include absolute element positions, which may make matching easier than in real models.
- The demo has not been tested on IFC exported from real authoring tools (Tekla, Allplan, Revit).

## Roadmap

1. **Make topology decisive.** Build joints with the *same* parts and dimensions but different contact arrangements (for example, bolts through the flange vs. through the web), where node-only models must fail.
2. **Abstention.** Score how well the model says "no match" on OOD queries, using a similarity threshold calibrated on the library.
3. **Real models.** Run the pipeline on joints taken from open IFC models.
4. **Agent tool.** Expose retrieval and fit checking as an MCP tool, so an AI agent can call it during design changes.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python data/build_dataset.py        # generate IFC joints + contact graphs
python model/train_and_eval.py      # train GINEConv, write model/benchmark_results.json
python benchmarks/run_eval.py       # MLP baseline, OOD and scalability → model/engineering_eval.json
streamlit run app/demo.py           # interactive 3D retrieval demo
pytest -q
```

## Stack

IfcOpenShell · PyTorch Geometric · SciPy (KD-tree contact detection) · Streamlit · Plotly
