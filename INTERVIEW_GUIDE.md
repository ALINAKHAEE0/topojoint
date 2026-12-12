# TopoJoint interview guide

## Walk through one failure

Run the [demo and checks](README.md#reproduce-the-study). Pick Q000, GINE, rank one. Seed 13 returns G014. Both assemblies have one plate and two bolts. The returned detail is extended while the query is flush. In [the saved run](evidence/results.json) the relevant IDs are 0, 12, 24, 84, 96 and 108. Change to Constraints and explain why its first result is relevant. Then inspect the edge table. A nearby box tells you little about load transfer.

## Problem and representation

1. **What is the prediction target?** Rank gallery assemblies for review. A synthetic predicate defines relevance from five design properties. There is no supervised prediction of resistance, buildability or approval.

2. **Why did the old loader lose fasteners?** In IFC4, IfcMechanicalFastener descends through IfcElementComponent. Restricting the query to IfcBuildingElement removed those instances before the type check. [Extraction](data/geometry.py) starts at IfcElement and checks relevant subtypes. A historical STEP regression expects four elements, including one shaft.

3. **Which coordinate system is used?** World-coordinate meshing resolves parent placements and returns SI vertices. The placement helper gives translations in project units. Scale the latter once. If a millimetre model appears 1,000 times too small, inspect this boundary before adjusting the threshold.

4. **Why a column frame instead of PCA?** The column provides a semantic reference. An I-section can have ambiguous axis signs and nearly equal principal values. A unique authored frame is more reproducible for this generator. If authors change local axes without changing shape, the representation can still change.

5. **How do you check volume?** Recenter the mesh for numerical stability and sum signed tetrahedral volumes using a dot product with a cross product, then take the absolute value. Check incidence, finite coordinates, indices and degenerate faces first. Opposite oriented edge pairs are necessary for the chosen closed-mesh model. They cannot exclude self-intersections.

6. **How do you verify bolt direction?** Serialize a two-plate case, reopen it and inspect sweep axes and world vertices. In [the test](tests/test_pipeline.py) a shaft has Y direction and extends past both the 105 and 129 mm faces. Its tessellated volume is checked against πr²L.

7. **What exactly is an edge?** Compute three nonnegative interval gaps, take their Euclidean norm and compare with 45 mm. This distance lower-bounds true solid separation because each box contains its solid. A low value only admits a potential neighbour. A beam web void illustrates a false positive.

8. **How expensive is the graph?** For V vertices and F faces, geometry checks include sorting O(F log F) edge codes. N elements generate O(N²) box comparisons with O(N) row scratch and O(N+E) graph storage. For large scenes, first index boxes or crop to candidate assemblies.

## Learning and alternatives

9. **Why GINEConv?** A message contains both neighbour features and encoded edge values. In [the encoder](model/train_and_eval.py) each node combines a trainable self term with a sum of rectified neighbour-plus-edge vectors, then applies a learned block. Two layers expose paths of up to two hops.

10. **Where does permutation invariance come from?** Relabel nodes and remap both edge index rows consistently. Shared weights and symmetric summation permute node outputs in the same way. Mean pooling removes that permutation. Floating-point reduction order can introduce small differences. Test reconstructed graphs as well as a tensor permutation.

11. **How is similarity computed?** Normalize the 16-vector to unit length and take its dot product with each candidate. On the unit sphere squared distance is 2 − 2 cosine, so Euclidean triplet training is compatible with cosine ordering. A high score is not a calibrated probability.

12. **What is the loss?** The hinge is max(0, d(anchor,positive) − d(anchor,negative) + 0.3). Training draws one positive other than the anchor and one negative per step per anchor. A sample with no positive fails construction explicitly. Easy random negatives may limit learning.

13. **What does the pooled control preserve?** It applies independent per-node networks to the same features and averages them. Type proportions, sizes, relative positions and orientation can already encode much of the target. Neighbour exchange could amplify nuisance degree on dense graphs.

14. **Which model won?** The rule solved the defined first-hit task. MLP averaged .769 Hit@1 against .747 for GINE. GINE averaged .849 MRR against .827. GINE led Hit@1 at seed 37 only. Small differences with three seeds do not establish superiority.

15. **What did the ablations establish?** Without edge attributes GINE averaged .397 Hit@1. Without types it reached .664. Removing positions, orientations and edge values gave .258. The latter is a combined intervention that retains adjacency and dimensions. It cannot isolate a single causal feature.

16. **How would you scale scoring?** For width H, message aggregation scales roughly with EH and node blocks with NH² per layer, plus edge projection. Scoring a query against M stored vectors costs O(16M), followed by O(M log M) full sorting. A top-k selection can reduce sorting overhead. Indexing only matters after timing at larger M.

## Experimental defense and debugging

17. **How is leakage constrained?** Training, validation, gallery and test use disjoint cut lengths and depths. Generator IDs never enter the node features. Triplets use training entries only. Validation calibrates rejection. All sets share a procedural generator, so this is a parameter holdout, with limited evidence for unfamiliar families.

18. **Is the screen an oracle?** It knows the exact predicate and can reconstruct its fields from the graph. The labels come independently from design parameters. This avoids reading relevance flags but intentionally gives the screen problem knowledge. If that knowledge is available, prefer it for this task.

19. **Can perfect Hit@1 coexist with imperfect recall?** Q000 has six positives. A relevant first item gives Hit@1 of one and Recall@1 of one sixth. Even five perfect results can recover at most five sixths. Precision measures relevant fraction among the requested slots.

20. **How do MAP and MRR differ?** For positives at ranks one and three, reciprocal rank is one. Average precision is (1 + 2/3)/2. MAP penalizes burying later positives. [The metric tests](tests/test_pipeline.py) add a second query and an absent one to check aggregation.

21. **What fixes the previous OOD experiment?** Change the actual extrusion placement to ±34° and mesh it. Build a gallery at ±32° and precheck every relevance set. Four-row queries get another compatible gallery. Query-only rigid transformations preserve identity. The smaller galleries make raw scores across scenarios hard to compare.

22. **How is absence evaluated?** Rank metrics require positives. For 48 absent queries, report a reason and measure false acceptance instead. Fit a cutoff using 48 answerable and 24 absent validation examples. GINE accepted 9.7% of absent and 68.9% of answerable test cases on average. Rejection alone can look good if all queries are refused.

23. **What does the real model establish?** The [audit](evidence/real.json) records 1,838 accepted meshes from 1,998 selected instances, including 1,001 fasteners. The model lacks an explicit reference column, so the full-building graph uses world axes. There are no independent relevance judgments or retrieval accuracy claims.

24. **How would you investigate an unexpected hit-rate jump?** Check gallery identity overlap and number of relevant items first. Recompute the same ranks from the stored split definition. Inspect the first five failures per seed, then compare the rule, pooled baseline and graph method on exactly the same queries. Finally check whether the gallery shrank or the implementation changed the denominator.

## Whiteboard exercise

Sketch Q000 and G014. Label the axes, the plate extension and six valid IDs. Write the triplet loss, derive the box-gap equation and explain why the deterministic baseline is the deployment choice for this synthetic task. Propose a blind panel of independently authored IFC details with reviewer disagreements recorded before fitting another model.
