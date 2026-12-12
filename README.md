# TopoJoint

**Find similar steel beam-to-column connections in a library of IFC4 assemblies.**

When a beam angle or section changes in a BIM model, which existing details are worth reviewing? TopoJoint ranks examples and shows the geometry behind each match. Its central question is whether a graph neural network can rank connections more accurately than a model that looks at the parts independently.

**What worked best?** A geometric screen ranked a relevant connection first for **all 120 synthetic queries** against 336 candidates. It had a built-in advantage. The same rule defined relevance, and the screen could recover all five inputs from the IFC geometry and element types. Passing this screen says nothing about structural capacity or approval for reuse.

The pooled MLP averaged **76.9% Hit@1** across three seeds and the graph model (GINE) averaged **74.7%**. GINE scored higher on mean reciprocal rank (0.849 vs. 0.827). These results give no clear winner between the learned models. For this task, use the rule when its inputs are available.

![Live IFC meshes, ranked candidate and proximity graph](evidence/demo.png)

[Watch four captured demo states](evidence/demo.gif) · [Previous interface](evidence/before.png) · [Initial audit](evidence/AUDIT.md) · [Interview guide](INTERVIEW_GUIDE.md)

## How it works

1. **Build the assembly.** The [generator](data/build_dataset.py) uses IfcOpenShell to create IFC4 solids for the column, beam, end plates and bolt shafts. The importer meshes them and expresses their geometry in the column's coordinate system.
2. **Connect nearby parts.** Each element becomes a node. Two nodes share an edge in each direction if their bounding boxes are at most 45 mm apart. A pair of nearby boxes can still contain parts that never touch.
3. **Rank the library.** The [two learned models](model/train_and_eval.py) use PyTorch Geometric and compare 16-dimensional embeddings by cosine similarity. Only GINE passes messages along edges. The benchmark also compares three simple baselines and a separate rule-based ranking.
4. **Inspect a match.** The [Streamlit demo](app/demo.py) displays the two assemblies and the query graph in Plotly. It keeps the original ranking visible even when the [geometric screen](model/criteria.py) flags a mismatch.

## Reproduce the study

Use an isolated Python 3.12 environment from this repository's root. The inspector uses checked-in rankings and regenerates geometry locally. No credentials, remote inference or downloaded model weights are needed.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[dev]"
python -m pytest -ra
ruff check .
python -m streamlit run app/demo.py
~~~

**Try a failed match.** Select **Q000**, **GINE** and rank **1** (seed 13). GINE picks **G014**. The beam angle differs by only 2°, but the query has a flush plate and G014 has an extended one. Their plate heights differ by 65 mm, beyond the 50 mm limit. Switch to **Constraints**. The first result, **G000**, has a flush plate and a height difference of 15 mm. Query and gallery IDs are independent.

~~~bash
python -m benchmarks.run_eval
python -m benchmarks.plot
python -m data.build_dataset
~~~

The first command builds fresh IFC4 entities in memory, meshes them, trains and writes [results](evidence/results.json) and [the inspector's top five](evidence/rankings.json). The second redraws the plot. The optional third command serializes the designs under output/ifc. STEP headers and GlobalIds vary. The parameter grid and sampling seeds are fixed. See [local checks](evidence/local-checks.txt), [environment](evidence/environment.txt) and [workflow](.github/workflows/ci.yml).

## Representation

~~~mermaid
flowchart LR
  A[Design grid] --> B[IFC4 solids]
  B --> C[SI world meshes]
  C --> D[Column frame and proximity graph]
  D --> E[Six ranking methods]
  A --> F[Independent parameter labels]
  F --> G[Evaluation]
  E --> G
  G --> H[Offline inspector]
~~~

[Geometry](data/geometry.py) filters IfcElement by column, beam, plate, mechanical fastener and member, including subclasses. Mesh creation uses world coordinates in metres. Only the placement translation needs the project's length scale. The importer checks IDs, representation, rigid placement, triangle degeneracy, oriented edge incidence and positive volume. It records failures. These checks cannot rule out every self-intersection or modeling error.

One column placement defines the local axes. With position t and rotation R, each world vertex p becomes Rᵀ(p − t). This avoids a principal-axis sign choice on symmetric sections. A reauthored local frame or multiple columns can invalidate that convention. The building audit explicitly uses world axes.

* Each node stores five type indicators, box midpoint and extents, cube root of mesh volume and the placement Z axis. For the generated extrusions that axis is their sweep direction. For arbitrary IFC solids it can be a poor orientation proxy.
* For boxes with bounds l and u, the gap is the Euclidean norm of the componentwise maximum of 0, lᵢ − uⱼ and lⱼ − uᵢ. A gap up to 45 mm creates both directed edges. The threshold is an exploratory neighbourhood scale, close to the short shaft and plate assembly dimensions. It has no structural meaning.
* Edge attributes are gap, midpoint distance, three direction components and axis cosine. Overlapping boxes can surround separated solids. Zero gap supplies no proof of contact.

## What counts as relevant?

[The generator](data/build_dataset.py) varies beam depth, cut length, yaw, one or two stacked plates, flush or extended height, bolt rows, flange widths and row spacing. Shafts cross plate faces along the normal. The skewed beam is translated to avoid passing through the plate at its nearer edge. It has no bevel detail. The model omits holes, heads, nuts, welds and toleranced interfaces. Stacked plates and shaft overlaps are idealizations.

[The screen](model/criteria.py) requires equal plate count, bolt count and extension class, yaw within 10° and plate heights within 50 mm. These choices define this synthetic search task. They are arbitrary similarity bands, with no Eurocode, fabrication, load or reuse approval. Training labels and test relevance come from generator parameters. The deterministic method uses counts, measured Z extents and beam axis from IFC features. It infers extension from a height difference above 40 mm. No method receives a sample ID, family label or relevance flag as a feature. The screen has privileged knowledge of the rule itself.

## Protocol and evidence

[Split definitions](data/build_dataset.py) group by cut length and depth. The 480 training examples use 0.48 and 0.60 m cuts. Validation uses 48 queries at 0.74 m and 24 absent calibration queries. Test uses 120 at 0.90 m. A distinct 336-member gallery uses 0.67 m. All four sets have disjoint beam depths and cut lengths. Training graphs span 5–10 nodes and 18–68 directed edges. This tests parameter transfer within a single generator. Familiar details still recur.

[Paired training](model/train_and_eval.py) uses a 32-wide shared design and normalized 16-dimensional mean-pooled embeddings. Two GINE layers aggregate rectified neighbour plus encoded edge messages. The MLP applies two blocks independently per node. Adam uses 0.003 learning rate, 0.0001 weight decay and 80 full-batch updates, with one nonself positive and one negative per anchor per step. The Euclidean triplet margin is 0.3. All variants share the same triplet schedule within each seed. Fixed settings, no test selection. Only rejection thresholds are fitted on validation, maximizing balanced accuracy with stricter ties preferred.

![Hit at one with sample standard deviations](evidence/benchmark.svg)

| Method | Hit@1 | Recall@5 | Precision@5 | MRR | MAP | Parameters | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|
| Properties | .017 | .030 | .040 | .068 | .079 | 0 | .0046 |
| Geometry | .483 | .440 | .588 | .671 | .562 | 0 | .0121 |
| Graph statistics | .100 | .179 | .240 | .279 | .326 | 0 | .0057 |
| Constraints | 1.000 | .750 | 1.000 | 1.000 | 1.000 | 0 | .1434 |
| Pooled MLP | .769 ± .073 | .445 | .599 | .827 | .626 | 5,392 | .0074 |
| GINE | .747 ± .067 | .450 | .602 | .849 | .655 | 5,618 | .0088 |

Numbers are fractions. Learned scores average seeds 13, 37 and 71 with sample SD for Hit@1. The raw report includes per-run metrics, thresholds, failure indices and dispersion. Three seeds offer limited precision. GINE led on Hit@1 for one of three seeds. Batched timings cover five repetitions of query encoding and scoring against cached gallery vectors on Apple M5, CPU, one Torch thread. They exclude IFC, sorting and UI. Simple properties use scaled volume, depth and thickness. Statistics use counts, edge count and volume. Geometry uses the mean and standard deviation of node features. All three use negative Euclidean distance. Learned methods use cosine similarity. Binary screen ties preserve gallery order.

### Reading the metrics

For each answerable query, let m be the number of relevant gallery entries and c the number recovered by rank K. Hit is the indicator c > 0, recall is c/m and precision is c/K. Reciprocal rank uses the first relevant rank. Average precision sums precision at every relevant rank and divides by m. All five are macro averages. Coverage is the answerable fraction. Returned fraction records nonempty rankings before thresholding. All 120 test queries have matches. The 48 absent queries have none. Undefined ranking metrics are null with a reason. Multiple positives explain why perfect first hits can coexist with .750 Recall@5.

### Robustness and negative results

| Condition | Pooled MLP Hit@1 | GINE Hit@1 |
|---|---:|---:|
| Physical yaw ±34°, 48 queries | 1.000 | .806 |
| Four bolt rows, 24 queries | .972 | 1.000 |
| 2 mm feature standard deviation | .781 | .747 |
| Translation, rotation, reversed order, millimetres or finer tessellation, each | .769 | .747 |

The first two use their own 48- and 24-item galleries with verified positives. Their smaller search spaces prevent a direct difficulty comparison with the main gallery. Noise affects midpoint and size features only, with positive size clamping. Edges remain fixed. On the transformed tests local GINE preserved every first index except under feature noise (98.3% retained). World-frame GINE fell to .014 on translation and .044 on rotation. The original frame coincides with world axes before transformation. These are specific probes, with no guarantee for arbitrary IFC authoring conventions.

Removing edge attributes gave .397 ± .133 Hit@1, removing type indicators .664 ± .086 and masking position, orientation and edge attributes .258 ± .073. The adjacency still carries geometry. Edge features help this network, while the comparison with the pooled baseline leaves the general value of message passing unresolved.

At ±44° against the ordinary gallery, the rule rejected every absent query. GINE accepted 9.7% of absent and 68.9% of answerable queries. MLP accepted 14.6% and 33.3% respectively. The geometry threshold rejected even the answerable test queries. Ranking metrics are computed before rejection. Threshold transfer is weak.

### Previous results and migration

The original 240 files each contained one shaft, yet their graphs had three nodes and zero shafts. Reported first-hit scores were .333, .350, .850 and .883 for properties, statistics, GINE and MLP. A [fresh baseline run](evidence/before-run.txt) gave .333, .367, .767 and .900. Historical OOD had zero valid matches. The redesign changes data, labels and splits, so subtraction across protocols would mislead. The original STEP samples, metadata, embeddings and checkpoint remain as archived evidence. They are outside the current pipeline. The unsafe serialized graph cache was retired. Never load untrusted pickles. The new inspector uses JSON and has no LLM recommendation path.

## Real IFC probe

[RestageIFC v1.0.0](https://zenodo.org/records/21470658) by Chu Han Wu, Görkem Can Ertemli, Martin von Hilchen, Sigrid Brell-Cokcan and Marit Zöcklein describes the demonstrator at RWTH Aachen's Reference Construction Site. © 2026 Chair of Individualized Production in Architecture, RWTH Aachen University and Construction Robotics GmbH. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The IFC4 file is unchanged and distributed by the source. Only derived measurements are included here. Download Restage_IP_ALL_MULTI_001.ifc from the record and check MD5 45b7223611d7a07e748c608bcbb1767b before reproducing.

~~~bash
python -m data.geometry /path/to/Restage_IP_ALL_MULTI_001.ifc
~~~

The [world-frame audit](evidence/real.json) accepted 1,838 of 1,998 selected elements (92.0%), including 1,001 fasteners, 575 plates, 189 beams and 73 members. It created 19,036 directed edges. Of 160 rejected elements, 122 failed mesh incidence, 21 lacked representation, ten had invalid frames and seven failed shape creation. There were no IfcColumn instances. This is extraction evidence only. No labeled real assembly pairs were available.

## Limits and next experiments

Graph construction examines all pairs. Retrieval scores every candidate. The dataset has no web cleats, mixed assemblies or real negative labels.

* **Isolate the value of topology.** Pair assemblies with the same part counts and dimensions but different attachment arrangements. Label the differences independently, then compare GINE and the pooled MLP with and without position features. This tests whether position alone explains the ranking.
* **Test rejection on unfamiliar details.** Hold out a family of independently authored IFC connections. Have engineers label relevant candidates and queries with no match before scoring. Freeze the validation thresholds and report both missed matches and false acceptances.

Ali Nakhaee · Computational Engineering & Spatial AI · Research background at the University of Stuttgart, ICD and IMPRS-IS. No repository license has been selected. MIT is an option for the owner's consideration.
