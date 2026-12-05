"""Adapter for capture/geometry.js workspace exports, with optional OpenUSD bindings."""

from .scene import SceneAdapter
from adaptive.core import digest


class CaptureAdapter(SceneAdapter):
    suffix = ".usda"

    def __init__(self, path, task=None):
        try:
            from pxr import Sdf, Usd, UsdGeom, Gf
        except ImportError as exc:
            raise ValueError("USDA input requires the optional usd-core package") from exc

        self.layer = Sdf.Layer.CreateAnonymous(".usda")
        self.layer.ImportFromString(path.read_text(encoding="utf-8-sig"))
        stage = Usd.Stage.Open(self.layer)
        root = stage.GetDefaultPrim()
        names = {"Desktop", "LaptopBase", "LaptopScreen"}
        if (not root or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z"
                or self.layer.GetExternalReferences() or root.GetPath().pathElementCount != 1
                or UsdGeom.Xformable(root).GetLocalTransformation() != Gf.Matrix4d(1)
                or {p.GetName() for p in stage.Traverse()} != names | {root.GetName()}
                or {p.GetName() for p in root.GetChildren()} != names):
            raise ValueError("unsupported capture structure, units, references or coordinate frame")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        ranges = {}
        self.parts = []
        for name in sorted(names):
            prim = root.GetChild(name)
            ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
            if (not prim.IsA(UsdGeom.Cube) or len(ops) != 1 or ops[0].GetOpName() != "xformOp:transform"
                    or ops[0].GetAttr().GetNumTimeSamples() or UsdGeom.Cube(prim).GetSizeAttr().GetNumTimeSamples()):
                raise ValueError(f"unsupported geometry or animated transform on {name}")
            if name == "Desktop":
                matrix = ops[0].Get()
                if any(abs(matrix[i][j]) > 1e-9 for i in range(3) for j in range(3) if i != j):
                    raise ValueError("rotated support requires polygon containment")
            else:
                self.parts.append(str(prim.GetPath()))
            ranges[name] = cache.ComputeWorldBound(prim).ComputeAlignedRange()

        bounds = Gf.Range3d(ranges["LaptopBase"])
        bounds.UnionWith(ranges["LaptopScreen"])

        def footprint(box, role):
            return dict(role=role, xy=list(box.GetMidpoint())[:2], size=list(box.GetSize())[:2])

        desk = footprint(ranges["Desktop"], "support")
        obstacle = dict(footprint(bounds, "obstacle"), support="Desktop")
        capabilities = {}
        for axis, label in enumerate("xy"):
            clearance = (desk["size"][axis] - obstacle["size"][axis]) / 2
            offset = desk["xy"][axis] - obstacle["xy"][axis]
            capabilities[f"obstacle.{label}"] = dict(entity="laptop", op="translate", axis=axis,
                                                     range=[offset - clearance, offset + clearance])
        super().__init__(dict(task=task or "", entities={"Desktop": desk, "laptop": obstacle},
                              relationships=[["laptop", "supported_by", "Desktop"]], capabilities=capabilities))
        self.scene.key = digest([self.scene.key, self.layer.ExportToString()])

    def write(self, changes, path):
        from pxr import Gf, Sdf, Usd

        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.TransferContent(self.layer)
        stage = Usd.Stage.Open(layer)
        for edit in changes:
            if edit["entity"] != "laptop" or edit["field"] != "xy":
                raise ValueError("unsupported capture edit")
            dx, dy = [x - y for x, y in zip(edit["value"], self.scene.entities["laptop"]["xy"], strict=True)]
            for part in self.parts:
                attr = stage.GetPrimAtPath(part).GetAttribute("xformOp:transform")
                matrix = attr.Get()
                matrix.SetTranslateOnly(matrix.ExtractTranslation() + Gf.Vec3d(dx, dy, 0))
                attr.Set(matrix)
        path.write_text(layer.ExportToString(), encoding="utf-8")
