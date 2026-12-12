import os
import json
import math
import random
import numpy as np
from scipy.spatial import cKDTree
import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
import torch
from torch_geometric.data import Data

NODE_TYPES = ["IfcColumn", "IfcBeam", "IfcPlate", "IfcMechanicalFastener"]

IPE_PROFILES = {
    "IPE240": (0.120, 0.240, 0.0062, 0.0098),
    "IPE300": (0.150, 0.300, 0.0071, 0.0107),
    "IPE360": (0.170, 0.360, 0.0080, 0.0127),
}
HEB_PROFILES = {
    "HEB200": (0.200, 0.200, 0.0090, 0.0150),
    "HEB240": (0.240, 0.240, 0.0100, 0.0170),
}

CONFIG_TYPES = [
    "flush_end_plate",      # 0: ورق انتهایی هم‌تراز + پیچ بالایی
    "extended_end_plate",   # 1: ورق انتهایی بیرون‌زده + پیچ بیرون‌زده بالا
    "fin_plate_web",        # 2: ورق برشی چسبیده به جان تیر + پیچ جان
    "single_angle_web",     # 3: یک نبشی L-Shape چسبیده به جان تیر + پیچ جان
]


def create_extruded_element(ifc_file, context, storey, ifc_class, name, profile, pos, rot_z_deg=0.0, depth=1.0):
    element = ifcopenshell.api.run("root.create_entity", ifc_file, ifc_class=ifc_class, name=name)
    ifcopenshell.api.run("spatial.assign_container", ifc_file, relating_structure=storey, products=[element])

    rad = math.radians(rot_z_deg)
    matrix = np.eye(4)
    matrix[0, 0], matrix[0, 1] = math.cos(rad), -math.sin(rad)
    matrix[1, 0], matrix[1, 1] = math.sin(rad), math.cos(rad)
    matrix[0, 3], matrix[1, 3], matrix[2, 3] = float(pos[0]), float(pos[1]), float(pos[2])

    ifcopenshell.api.run("geometry.edit_object_placement", ifc_file, product=element, matrix=matrix)

    origin = ifc_file.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc_file.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, -depth / 2.0))
    )
    solid = ifc_file.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=origin,
        ExtrudedDirection=ifc_file.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
        Depth=float(depth)
    )
    rep = ifc_file.create_entity(
        "IfcShapeRepresentation", ContextOfItems=context, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[solid]
    )
    element.Representation = ifc_file.create_entity("IfcProductDefinitionShape", Representations=[rep])
    return element


def local_to_world(x0: float, y0: float, local_x: float, local_y: float, rad: float) -> tuple[float, float]:
    """تبدیل مختصات محلی تیر چرخیده به مختصات جهانی"""
    wx = x0 + local_x * math.cos(rad) - local_y * math.sin(rad)
    wy = y0 + local_x * math.sin(rad) + local_y * math.cos(rad)
    return wx, wy


def generate_joint_ifc(sample_id: int, config_idx: int, out_dir: str) -> tuple[str, dict]:
    cfg_name = CONFIG_TYPES[config_idx]
    ifc = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcProject", name=f"Node_{sample_id}")

    length_unit = ifc.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE")
    unit_assign = ifc.create_entity("IfcUnitAssignment", Units=[length_unit])
    project.UnitsInContext = unit_assign

    context = ifcopenshell.api.run("context.add_context", ifc, context_type="Model")
    body_ctx = ifcopenshell.api.run(
        "context.add_context", ifc, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=context
    )
    site = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcBuilding", name="Frame")
    storey = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcBuildingStorey", name="L1")
    ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=site, products=[building])
    ifcopenshell.api.run("aggregate.assign_object", ifc, relating_object=building, products=[storey])

    col_name = random.choice(list(HEB_PROFILES.keys()))
    beam_name = random.choice(list(IPE_PROFILES.keys()))
    cw, ch, c_tw, c_tf = HEB_PROFILES[col_name]
    bw, bh, b_tw, b_tf = IPE_PROFILES[beam_name]
    skew_deg = random.uniform(-22.0, 22.0)
    rad = math.radians(skew_deg)

    # 1. ستون I-Shape
    col_prof = ifc.create_entity(
        "IfcIShapeProfileDef", ProfileType="AREA", ProfileName=col_name,
        OverallWidth=cw, OverallDepth=ch, WebThickness=c_tw, FlangeThickness=c_tf
    )
    create_extruded_element(ifc, body_ctx, storey, "IfcColumn", f"Col_{col_name}", col_prof, (0.0, 0.0, 0.0), 0.0, depth=0.9)

    # نقطه اتصال روی وجه +X ستون
    face_x = ch / 2.0
    beam_len = 0.65
    plate_t = random.choice([0.012, 0.015, 0.018])
    beam_start_local_x = plate_t if "end_plate" in cfg_name else 0.002
    bx, by = local_to_world(face_x, 0.0, beam_start_local_x + beam_len / 2.0, 0.0, rad)

    # 2. تیر I-Shape
    beam_prof = ifc.create_entity(
        "IfcIShapeProfileDef", ProfileType="AREA", ProfileName=beam_name,
        OverallWidth=bw, OverallDepth=bh, WebThickness=b_tw, FlangeThickness=b_tf
    )
    beam_el = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcBeam", name=f"Beam_{beam_name}")
    ifcopenshell.api.run("spatial.assign_container", ifc, relating_structure=storey, products=[beam_el])
    b_mat = np.eye(4)
    b_mat[0, 0], b_mat[0, 1] = math.cos(rad), -math.sin(rad)
    b_mat[1, 0], b_mat[1, 1] = math.sin(rad), math.cos(rad)
    b_mat[0, 3], b_mat[1, 3], b_mat[2, 3] = bx, by, 0.0
    ifcopenshell.api.run("geometry.edit_object_placement", ifc, product=beam_el, matrix=b_mat)
    b_origin = ifc.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(-beam_len / 2.0, 0.0, 0.0)),
        Axis=ifc.create_entity("IfcDirection", DirectionRatios=(1.0, 0.0, 0.0)),
        RefDirection=ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 1.0, 0.0))
    )
    b_solid = ifc.create_entity(
        "IfcExtrudedAreaSolid", SweptArea=beam_prof, Position=b_origin,
        ExtrudedDirection=ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)), Depth=beam_len
    )
    b_rep = ifc.create_entity("IfcShapeRepresentation", ContextOfItems=body_ctx, RepresentationIdentifier="Body", RepresentationType="SweptSolid", Items=[b_solid])
    beam_el.Representation = ifc.create_entity("IfcProductDefinitionShape", Representations=[b_rep])

    # 3. اجزای اتصال با تماس واقعی در مختصات چرخیده
    bolt_prof = ifc.create_entity("IfcCircleProfileDef", ProfileType="AREA", Radius=0.011)

    if cfg_name == "flush_end_plate":
        px, py = local_to_world(face_x, 0.0, plate_t / 2.0, 0.0, rad)
        bx_bolt, by_bolt = local_to_world(face_x, 0.0, plate_t + 0.01, 0.0, rad)
        p_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=plate_t, YDim=bw + 0.02)
        create_extruded_element(ifc, body_ctx, storey, "IfcPlate", "FlushPlate", p_prof, (px, py, 0.0), skew_deg, depth=bh)
        create_extruded_element(ifc, body_ctx, storey, "IfcMechanicalFastener", "FlushBolt", bolt_prof, (bx_bolt, by_bolt, bh * 0.25), skew_deg, depth=0.04)
        plate_h = bh

    elif cfg_name == "extended_end_plate":
        plate_h = bh + 0.08
        px, py = local_to_world(face_x, 0.0, plate_t / 2.0, 0.0, rad)
        bx_bolt, by_bolt = local_to_world(face_x, 0.0, plate_t + 0.01, 0.0, rad)
        p_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=plate_t, YDim=bw + 0.02)
        create_extruded_element(ifc, body_ctx, storey, "IfcPlate", "ExtendedPlate", p_prof, (px, py, 0.04), skew_deg, depth=plate_h)
        create_extruded_element(ifc, body_ctx, storey, "IfcMechanicalFastener", "ExtendedBolt", bolt_prof, (bx_bolt, by_bolt, bh * 0.5 + 0.04), skew_deg, depth=0.04)

    elif cfg_name == "fin_plate_web":
        plate_h = bh * 0.65
        local_y_plate = (b_tw / 2.0) + (plate_t / 2.0)
        px, py = local_to_world(face_x, 0.0, 0.055, local_y_plate, rad)
        bx_bolt, by_bolt = local_to_world(face_x, 0.0, 0.075, local_y_plate + plate_t / 2.0 + 0.005, rad)
        p_prof = ifc.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=0.11, YDim=plate_t)
        create_extruded_element(ifc, body_ctx, storey, "IfcPlate", "FinPlate", p_prof, (px, py, 0.0), skew_deg, depth=plate_h)
        create_extruded_element(ifc, body_ctx, storey, "IfcMechanicalFastener", "FinBolt", bolt_prof, (bx_bolt, by_bolt, 0.0), skew_deg, depth=0.04)

    elif cfg_name == "single_angle_web":
        plate_h = bh * 0.65
        local_y_angle = (b_tw / 2.0) + 0.004
        px, py = local_to_world(face_x, 0.0, 0.006, local_y_angle, rad)
        bx_bolt, by_bolt = local_to_world(face_x, 0.0, 0.045, local_y_angle + 0.01, rad)
        l_prof = ifc.create_entity("IfcLShapeProfileDef", ProfileType="AREA", Depth=0.08, Width=0.08, Thickness=0.008)
        create_extruded_element(ifc, body_ctx, storey, "IfcPlate", "AngleCleat", l_prof, (px, py, 0.0), skew_deg, depth=plate_h)
        create_extruded_element(ifc, body_ctx, storey, "IfcMechanicalFastener", "AngleBolt", bolt_prof, (bx_bolt, by_bolt, 0.0), skew_deg, depth=0.04)

    file_path = os.path.join(out_dir, f"joint_{sample_id:04d}_{cfg_name}.ifc")
    ifc.write(file_path)

    meta = {
        "sample_id": sample_id,
        "config_idx": config_idx,
        "config_name": cfg_name,
        "col_profile": col_name,
        "beam_profile": beam_name,
        "beam_height_m": bh,
        "beam_flange_t_m": b_tf,
        "clear_web_height_m": round(bh - 2 * b_tf, 4),
        "plate_height_m": round(plate_h, 4),
        "plate_thickness_m": plate_t,
        "skew_deg": round(skew_deg, 2),
        "ifc_path": file_path
    }
    return file_path, meta


def parse_ifc_with_mesh_contact(ifc_path: str, meta: dict) -> tuple[Data, dict]:
    ifc = ifcopenshell.open(ifc_path)
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)

    elements = [e for e in ifc.by_type("IfcBuildingElement") if e.is_a() in NODE_TYPES]
    node_feats, mesh_trees, centers, dims_list = [], [], [], []
    total_vol = 0.0

    for el in elements:
        shape = ifcopenshell.geom.create_shape(settings, el)
        verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
        faces = np.array(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)

        tri_centers = verts[faces].mean(axis=1)
        surface_pts = np.vstack([verts, tri_centers])
        mesh_trees.append(cKDTree(surface_pts))

        min_pt, max_pt = verts.min(axis=0), verts.max(axis=0)
        center = (min_pt + max_pt) / 2.0
        dims = max_pt - min_pt

        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        vol = float(abs(np.sum(np.cross(v0, v1) * v2)) / 6.0)
        total_vol += vol

        centers.append(center)
        dims_list.append(dims)

        one_hot = [1.0 if el.is_a() == t else 0.0 for t in NODE_TYPES]
        node_feats.append(one_hot + list(center) + list(dims) + [vol])

    edge_index, edge_attr = [], []
    n = len(elements)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dists, _ = mesh_trees[i].query(mesh_trees[j].data, k=1)
            true_surface_dist = float(np.min(dists))

            if true_surface_dist < 0.085:
                edge_index.append([i, j])
                c_diff = centers[j] - centers[i]
                c_dist = float(np.linalg.norm(c_diff)) + 1e-6
                u_dir = c_diff / c_dist
                dim_ratio = float(np.linalg.norm(dims_list[j]) / (np.linalg.norm(dims_list[i]) + 1e-6))
                edge_attr.append([true_surface_dist, c_dist, u_dir[0], u_dir[1], u_dir[2], dim_ratio])

    graph = Data(
        x=torch.tensor(node_feats, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous() if edge_index else torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float) if edge_attr else torch.empty((0, 6), dtype=torch.float),
        y=torch.tensor([meta["config_idx"]], dtype=torch.long),
        sample_id=meta["sample_id"]
    )

    meta["total_volume_m3"] = round(total_vol, 6)
    meta["total_weight_kg"] = round(total_vol * 7850.0, 2)
    meta["num_elements"] = n
    meta["num_true_contacts"] = len(edge_index)
    return graph, meta


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    out_ifc = "data/ifc_samples"
    os.makedirs(out_ifc, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    num_samples = 240
    graphs, meta_list = [], []

    print(f"Building {num_samples} IFC4 steel joints with verified mesh-to-mesh contacts...")
    for idx in range(num_samples):
        cfg = idx % len(CONFIG_TYPES)
        path, params = generate_joint_ifc(idx, cfg, out_ifc)
        g, enriched_meta = parse_ifc_with_mesh_contact(path, params)
        graphs.append(g)
        meta_list.append(enriched_meta)

    torch.save(graphs, "data/processed/steel_joints_final.pt")
    with open("data/processed/metadata_final.json", "w") as f:
        json.dump(meta_list, f, indent=2)

    min_edges = min(m["num_true_contacts"] for m in meta_list)
    print(f"Done! Min contact edges across all 240 models: {min_edges}")
