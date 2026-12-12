import collections
import json

import ifcopenshell as ios
import numpy as np

from data.build_dataset import parse_ifc_with_mesh_contact

m = json.load(open("data/processed/metadata_final.json"))
print("metadata", collections.Counter(x["num_elements"] for x in m))
counts = collections.Counter()
for row in m:
    f = ios.open(row["ifc_path"])
    graph, _ = parse_ifc_with_mesh_contact(row["ifc_path"], row)
    counts[
        (len(f.by_type("IfcMechanicalFastener")), graph.num_nodes, int(graph.x[:, 3].sum()))
    ] += 1
print("IFC fasteners, graph nodes, graph fasteners", counts)
print("embedding shape", np.load("data/processed/all_embeddings.npy", allow_pickle=False).shape)
