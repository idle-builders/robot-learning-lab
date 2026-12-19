"""World-frame OCC primitives and booleans used by the body builders."""

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopTools import TopTools_ListOfShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec


FUZZY = 1e-4


def box(lo, hi):
    lo = [float(v) for v in lo]; hi = [float(v) for v in hi]
    return BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()


def cylinder(p0, p1, r):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d = p1 - p0; h = float(np.linalg.norm(d))
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p0), gp_Dir(*(d / h))), float(r), h).Shape()


def _bool(op, a, b):
    args = TopTools_ListOfShape(); args.Append(a)
    tools = TopTools_ListOfShape(); tools.Append(b)
    o = op(); o.SetArguments(args); o.SetTools(tools); o.SetFuzzyValue(FUZZY); o.SetRunParallel(False); o.Build()
    if not o.IsDone():
        raise RuntimeError(f"{op.__name__} failed")
    return o.Shape()


def common(a, b):
    return _bool(BRepAlgoAPI_Common, a, b)


def cut(a, *bs):
    for b in bs:
        a = _bool(BRepAlgoAPI_Cut, a, b)
    return a


def fuse(a, *bs):
    for b in bs:
        if b is None or volume(b) < 1e-6:
            continue
        a = _bool(BRepAlgoAPI_Fuse, a, b)
    return unify(a)


def unify(s):
    u = ShapeUpgrade_UnifySameDomain(s, True, True, False); u.Build()
    return u.Shape()


def volume(s) -> float:
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g)
    return float(g.Mass())


def n_solids(s) -> int:
    e = TopExp_Explorer(s, TopAbs_SOLID); n = 0
    while e.More():
        n += 1; e.Next()
    return n


def valid(s) -> bool:
    return bool(BRepCheck_Analyzer(s).IsValid())


def translate(s, d):
    t = gp_Trsf(); t.SetTranslation(gp_Vec(*[float(v) for v in d]))
    return BRepBuilderAPI_Transform(s, t, True).Shape()


def mirror_x(s):
    from OCP.gp import gp_Ax2 as _A
    t = gp_Trsf(); t.SetMirror(_A(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
    return BRepBuilderAPI_Transform(s, t, True).Shape()


def cut_many(shape, tools, min_keep: float = 0.5, sequential: bool = False):
    """Cut a list of tool solids in one boolean (tools fused into one compound first)."""
    if not tools:
        return shape
    v0 = volume(shape)
    if sequential:  # mutually overlapping tools (e.g. swept copies): one boolean per tool
        for t in tools:
            shape = _bool(BRepAlgoAPI_Cut, shape, t)
        return shape
    args = TopTools_ListOfShape(); args.Append(shape)
    tl = TopTools_ListOfShape()
    for t in tools:
        tl.Append(t)
    o = BRepAlgoAPI_Cut(); o.SetArguments(args); o.SetTools(tl); o.SetFuzzyValue(FUZZY); o.SetRunParallel(False); o.Build()
    res = o.Shape() if o.IsDone() else None
    if res is None or volume(res) < min_keep * v0:
        # the one-shot boolean lost the body (touching or coplanar tools); cut one tool at a time
        res = shape
        for t in tools:
            nxt = _bool(BRepAlgoAPI_Cut, res, t)
            if volume(nxt) >= min_keep * volume(res):
                res = nxt
            else:
                raise RuntimeError("cut removed more than half of the part; check the tool")
    return res


def largest_solid(s):
    e = TopExp_Explorer(s, TopAbs_SOLID); best, bv = None, -1
    while e.More():
        v = volume(e.Current())
        if v > bv:
            best, bv = e.Current(), v
        e.Next()
    return best


def solids(s):
    out = []; e = TopExp_Explorer(s, TopAbs_SOLID)
    while e.More():
        out.append(e.Current()); e.Next()
    return out
