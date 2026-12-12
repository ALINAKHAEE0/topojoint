"""Small IFC4 assemblies. Dimensions are synthetic design parameters, in metres."""

import math
from dataclasses import asdict, dataclass
from itertools import product

import ifcopenshell as ios
import ifcopenshell.api
import numpy as np

from data.geometry import extract, graph


@dataclass(frozen=True)
class Joint:
    height: float
    length: float
    angle: float
    rows: int
    extended: bool
    plates: int

    @property
    def plate_height(self):
        return self.height + 0.08 * self.extended

    def labels(self):
        return dict(
            beam_height_m=self.height,
            plate_height_m=self.plate_height,
            skew_deg=self.angle,
            bolts=2 * self.rows,
            plates=self.plates,
            extended=self.extended,
        )


def designs(split):
    # Length identifies a cut-length template. Query depths are also held out.
    lengths, depths, angles, rows = {
        "train": ([0.48, 0.60], [0.22, 0.28, 0.34, 0.40], [-18, -9, 0, 9, 18], [1, 2, 3]),
        "validation": ([0.74], [0.31], [-15, -4, 4, 15], [1, 2, 3]),
        "test": ([0.90], [0.25, 0.37], [-14, -7, 2, 10, 16], [1, 2, 3]),
        "gallery": ([0.67], [0.235, 0.295, 0.355, 0.415], [-18, -12, -6, 0, 6, 12, 18], [1, 2, 3]),
        "angle": ([0.90], [0.25, 0.37], [-34, 34], [1, 2, 3]),
        "angle_gallery": ([0.67], [0.235, 0.355], [-32, 32], [1, 2, 3]),
        "topology": ([0.90], [0.25, 0.37], [-14, 2, 16], [4]),
        "topology_gallery": ([0.67], [0.235, 0.355], [-12, 0, 18], [4]),
        "absent": ([0.90], [0.25, 0.37], [-44, 44], [1, 2, 3]),
        "calibration": ([0.74], [0.31], [-30, 30], [1, 2, 3]),
    }[split]
    return [Joint(*args) for args in product(depths, lengths, angles, rows, [False, True], [1, 2])]


def make_ifc(j: Joint, rotation=None, offset=(0.0, 0.0, 0.0), millimetres=False):
    f = ios.file(schema="IFC4")
    scale = 1000.0 if millimetres else 1.0
    world = np.eye(3) if rotation is None else np.asarray(rotation)

    def root(kind, name):
        return f.create_entity(kind, GlobalId=ios.guid.new(), Name=name)

    project = root("IfcProject", "Joint study")
    unit = f.create_entity(
        "IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE", Prefix="MILLI" if millimetres else None
    )
    project.UnitsInContext = f.createIfcUnitAssignment([unit])
    ctx = ios.api.run("context.add_context", f, context_type="Model")
    body = ios.api.run(
        "context.add_context",
        f,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=ctx,
    )
    parent = project
    for kind in ["IfcSite", "IfcBuilding", "IfcBuildingStorey"]:
        child = root(kind, kind[3:])
        f.create_entity(
            "IfcRelAggregates",
            GlobalId=ios.guid.new(),
            RelatingObject=parent,
            RelatedObjects=[child],
        )
        parent = child

    def direction(v):
        return f.createIfcDirection([float(a) for a in v])

    def frame(origin, axis, ref):
        return f.createIfcAxis2Placement3D(
            f.createIfcCartesianPoint([float(scale * a) for a in origin]),
            direction(axis),
            direction(ref),
        )

    parent.ObjectPlacement = f.createIfcLocalPlacement(
        None, frame(offset, world[:, 2], world[:, 0])
    )
    elements = []

    def add(kind, name, profile, center, depth, axis=(0, 0, 1), ref=(1, 0, 0)):
        element = root(kind, name)
        element.ObjectPlacement = f.createIfcLocalPlacement(
            parent.ObjectPlacement, frame(center, axis, ref)
        )
        base = frame((0, 0, -depth / 2), (0, 0, 1), (1, 0, 0))
        solid = f.createIfcExtrudedAreaSolid(
            profile, base, direction((0, 0, 1)), float(depth * scale)
        )
        rep = f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])
        element.Representation = f.createIfcProductDefinitionShape(None, None, [rep])
        elements.append(element)

    def section(width, height):
        return f.create_entity(
            "IfcIShapeProfileDef",
            ProfileType="AREA",
            OverallWidth=width * scale,
            OverallDepth=height * scale,
            WebThickness=0.008 * scale,
            FlangeThickness=0.014 * scale,
        )

    side = 0.21 if j.height < 0.3 else 0.25
    face = side / 2
    add("IfcColumn", "Reference", section(side, side), (0, 0, 0), 0.85)
    # Column flange faces +Y. The plate stack stays on that face as beam yaw changes.
    t = 0.012 if j.height < 0.32 else 0.018
    for n in range(j.plates):
        rect = f.create_entity(
            "IfcRectangleProfileDef", ProfileType="AREA", XDim=0.20 * scale, YDim=t * scale
        )
        add("IfcPlate", f"End plate {n + 1}", rect, (0, face + (n + 0.5) * t, 0), j.plate_height)
    a = math.radians(j.angle)
    axis = np.array([math.sin(a), math.cos(a), 0])
    width = j.height * 0.45
    start = face + t * j.plates + abs(math.sin(a)) * width / 2
    center = np.array([0, start, 0]) + axis * j.length / 2
    add(
        "IfcBeam",
        "Skew member",
        section(width, j.height),
        center,
        j.length,
        axis,
        (-math.cos(a), math.sin(a), 0),
    )
    bolt = f.create_entity("IfcCircleProfileDef", ProfileType="AREA", Radius=0.009 * scale)
    span = j.plate_height - 0.10
    for row in range(j.rows):
        z = 0 if j.rows == 1 else span * (row / (j.rows - 1) - 0.5)
        for x in (-0.062, 0.062):
            add(
                "IfcMechanicalFastener",
                "Bolt shaft",
                bolt,
                (x, face + j.plates * t / 2, z),
                j.plates * t + 0.034,
                (0, 1, 0),
            )
    f.create_entity(
        "IfcRelContainedInSpatialStructure",
        GlobalId=ios.guid.new(),
        RelatingStructure=parent,
        RelatedElements=elements,
    )
    return f


def sample(j, **kwargs):
    deflection = kwargs.pop("deflection", 0.001)
    meshes, issues = extract(make_ifc(j, **kwargs), deflection)
    if issues or len(meshes) != 2 + j.plates + j.rows * 2:
        raise ValueError(f"Incomplete assembly {asdict(j)} {issues}")
    return meshes, graph(meshes)


if __name__ == "__main__":
    from pathlib import Path

    dest = Path("output/ifc")
    dest.mkdir(parents=True, exist_ok=True)
    for split in [
        "train",
        "validation",
        "gallery",
        "test",
        "angle",
        "angle_gallery",
        "topology",
        "topology_gallery",
        "absent",
        "calibration",
    ]:
        for i, joint in enumerate(designs(split)):
            make_ifc(joint).write(str(dest / f"{split}-{i}.ifc"))
