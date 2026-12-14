"""The body's hardware set (hardware-set.json) as items, and the match of a BOM line's spec against it.

  .venv/bin/python -B robot/body/standard-hardware/hardware_set.py     # print the set, one line per item

robot/body/bom/build.py calls check(lines) and reports each hardware line outside the set (hardware_outside_set) or
declared under another line id than the set's (hardware_spelling)."""
from __future__ import annotations

import json
from pathlib import Path

SET_FILE = Path(__file__).resolve().parent / "hardware-set.json"
KINDS = ("screw", "sleeve", "spacer", "nut", "washer", "insert", "threaded_sleeve")
TOL = 0.01


def load(path=SET_FILE):
    return json.loads(Path(path).read_text())


def items(hs=None):
    """Every item of the set: dict(id, name, kind, key) where key is what a line's spec must carry."""
    hs = hs or load()
    out = []
    s = hs["screws"]
    for t, Ls in s["lengths_mm"].items():
        for L in Ls:
            out.append(dict(id=f"hw:{t}-x-{L:g}-{s['head'].replace(' ', '-')}", name=f"{t} x {L:g} {s['head']}", kind="screw",
                            key=dict(thread=t, family=s["family"], standard=s["head"], length_mm=L)))
    tb = hs["tubes"]
    for t, d in tb["sizes"].items():
        for L in tb["lengths_mm"]:
            od, id_ = d["outer_dia_mm"], d["inner_dia_mm"]
            out.append(dict(id=f"sleeve:{od:g}x{id_:g}x{L:g}", name=f"304 steel sleeve {od:g} x {id_:g} x {L:g} mm ({t})", kind="sleeve",
                            kinds=tb["kinds"], key=dict(outer_dia_mm=od, inner_dia_mm=id_, length_mm=L)))
    n = hs["nuts"]
    for t, d in n["sizes"].items():
        out.append(dict(id=f"hw:{t}-hex-nut-{n['standard'].replace(' ', '-')}", name=f"{t} hex nut {n['standard']}", kind="nut",
                        key=dict(thread=t, standard=n["standard"])))
    w = hs["washers"]
    for t, d in w["sizes"].items():
        out.append(dict(id=f"hw:{t}-washer-{w['standard'].replace(' ', '-')}",
                        name=f"{t} washer {w['standard']} ({d['inner_dia_mm']:g} / {d['outer_dia_mm']:g} x {d['thickness_mm']:g})", kind="washer",
                        key=dict(inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"], thickness_mm=d["thickness_mm"])))
    sh = hs["shims"]
    for d in sh["sizes"]:
        dims = f"{d['inner_dia_mm']:g}x{d['outer_dia_mm']:g}x{d['thickness_mm']:g}"
        out.append(dict(id=f"shim:{sh['standard'].replace(' ', '')}-{dims}", name=f"{sh['standard']} stainless shim ring {dims.replace('x', ' x ')} mm",
                        kind="washer", key=dict(standard=sh["standard"], inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"],
                                                thickness_mm=d["thickness_mm"])))
    ins = hs["inserts"]
    for t, d in ins["sizes"].items():
        out.append(dict(id=f"insert:{t}x{d['length_mm']:g}-brass-heat-set", name=f"Brass knurled heat-set insert {t} x {d['length_mm']:g} mm",
                        kind="insert", key=dict(thread=t, length_mm=d["length_mm"], outer_dia_mm=d["outer_dia_mm"])))
    return out


def _same(a, b):
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - b) <= TOL
        except (TypeError, ValueError):
            return False
    return a == b


def match(spec, its):
    """The set item a spec is, or None."""
    k = (spec or {}).get("kind")
    for it in its:
        if k not in it.get("kinds", [it["kind"]]):
            continue
        if all(_same(spec.get(f), v) for f, v in it["key"].items()):
            return it
    return None


def check(lines, hs=None):
    """(line, item or None, problem) for each hardware line of the BOM that is outside the set or not under its id."""
    hs = hs or load()
    its, exc = items(hs), {e["line"] for e in hs.get("exceptions", [])}
    out = []
    for l in lines:
        spec = l.get("spec") or {}
        if spec.get("kind") not in KINDS or l["id"] in exc:
            continue
        it = match(spec, its)
        if it is None:
            out.append((l, None, "hardware_outside_set"))
        elif it["id"] != l["id"]:
            out.append((l, it, "hardware_spelling"))
    return out


if __name__ == "__main__":
    for it in items():
        print(f"{it['kind']:7} {it['id']:32} {it['name']}")
