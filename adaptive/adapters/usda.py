"""Adapter for capture/geometry.js workspace exports, with optional OpenUSD bindings."""

from .capture import CaptureLayoutAdapter, layout
from adaptive.core import digest


class CaptureAdapter(CaptureLayoutAdapter):
    suffix = ".usda"

    def __init__(self, path, task=None):
        try:
            from pxr import Sdf, Usd, UsdGeom, Gf
        except ImportError as exc:
            raise ValueError("USDA input requires the optional usd-core package") from exc

        self.layer = Sdf.Layer.CreateAnonymous(".usda")
        if path.suffix.lower() == ".usda":
            self.layer.ImportFromString(path.read_text(encoding="utf-8-sig"))
        else:
            source = Sdf.Layer.FindOrOpen(str(path.resolve()))
            if not source:
                raise ValueError("unable to open USD layer")
            self.layer.TransferContent(source)
        stage = Usd.Stage.Open(self.layer)
        root = stage.GetDefaultPrim()
        leaves = {}
        fixed = set()
        for prim in root.GetChildren() if root else []:
            if prim.GetName().startswith("Assembly_") and prim.IsA(UsdGeom.Xform):
                if UsdGeom.Xformable(prim).GetLocalTransformation() != Gf.Matrix4d(1):
                    raise ValueError("unsupported transformed assembly")
                children = list(prim.GetChildren())
                if any(p.GetName() == "Desktop" for p in children):
                    fixed.update(p.GetName() for p in children)
            else:
                children = [prim]
            for child in children:
                if child.GetChildren() or child.GetName() in leaves:
                    raise ValueError("unsupported nested or duplicate capture primitive")
                leaves[child.GetName()] = child
        names = set(leaves)
        manual = names == {"Desktop", "LaptopBase", "LaptopScreen"}
        detected = "Desktop" in names and all(n.startswith("Object_") for n in names - {"Desktop"})
        if (not root or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z"
                or self.layer.GetExternalReferences() or root.GetPath().pathElementCount != 1
                or UsdGeom.Xformable(root).GetLocalTransformation() != Gf.Matrix4d(1)
                or not (manual or detected)):
            raise ValueError("unsupported capture structure, units, references or coordinate frame")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        parts = {}
        self.parts = {}
        for name in sorted(names):
            prim = leaves[name]
            ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
            expected = ["transform"] if manual else ["translate","rotateZ","rotateX","scale"]
            if detected and prim.HasAttribute("xformOp:translate:fromHinge"):
                expected.append("translate:fromHinge")
            if (not (prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder))
                    or [op.GetOpName() for op in ops] != ["xformOp:"+s for s in expected]
                    or any(attr.GetNumTimeSamples() for attr in prim.GetAttributes())):
                raise ValueError(f"unsupported geometry or animated transform on {name}")
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            footprint = dict(xy=list(box.GetMidpoint())[:2], size=list(box.GetSize())[:2])
            if name == "Desktop":
                matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
                if any(abs(matrix[i][j]) > 1e-9 for i in range(3) for j in range(3) if i != j):
                    raise ValueError("rotated support requires polygon containment")
                cylinder = prim.IsA(UsdGeom.Cylinder)
                if cylinder and UsdGeom.Cylinder(prim).GetAxisAttr().Get() != "Z":
                    raise ValueError("unsupported desktop cylinder axis")
                desk = dict(footprint, role="support", shape="cylinder" if cylinder else "box")
            else:
                if name in fixed or (detected and box.GetMax()[2] <= 1e-9 and box.GetMidpoint()[2] < 0):
                    continue
                self.parts[str(prim.GetPath())] = ops[0].GetOpName()
                parts[name] = footprint
        self.assembly = "laptop" if manual else "assembly"
        super().__init__(layout(desk, parts, self.assembly, task))
        self.scene.key = digest([self.scene.key, self.layer.ExportToString()])

    def write(self, changes, path):
        from pxr import Gf, Sdf, Usd

        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.TransferContent(self.layer)
        stage = Usd.Stage.Open(layer)
        for edit in changes:
            if edit["entity"] != self.assembly or edit["field"] != "xy":
                raise ValueError("unsupported capture edit")
            dx, dy = [x-y for x,y in zip(edit["value"], self.scene.entities[self.assembly]["xy"], strict=True)]
            for part, op in self.parts.items():
                attr = stage.GetPrimAtPath(part).GetAttribute(op)
                value = attr.Get()
                shift = Gf.Vec3d(dx, dy, 0)
                if op == "xformOp:transform":
                    value.SetTranslateOnly(value.ExtractTranslation() + shift)
                    attr.Set(value)
                else:
                    attr.Set(value + shift)
        path.write_text(layer.ExportToString(), encoding="utf-8")
